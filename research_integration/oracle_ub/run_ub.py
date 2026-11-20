"""UB-E2: oracle upper bound of the native P1 update path on blur (see PROTOCOL.md).

Native imagenet/method/doco.py is untouched; arms are runtime hooks on one DOCO instance.
"""
import argparse
import copy
import csv
import json
import os
import random
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.cluster import KMeans

from research_integration.hguc_e0 import update_e0 as e0
from research_integration.hguc_e0.run_e0 import CACHE, CORRUPTIONS, domain_path
from research_integration.hguc_e0.serialization import report, report_failure
from research_integration.hguc_e1.run_e1 import restore

HERE = Path(__file__).resolve().parent
WINDOW = 20
PROBE_BATCHES = 16
WINDOW_START = {"glass_blur": 0, "defocus_blur": 20}
ARMS = ("NONE", "ORACLE_CE", "ORACLE_ID", "FROZEN")
EVAL_AFTER = (1, 5, 10, 20)
NORM_TOL = 0.01


def snapshot(model):
    return {"prompt": model.model.prompts.detach().cpu().clone(),
            "stats": [x.detach().cpu().clone() for x in model.adapted_prompt_stats],
            "optimizer": copy.deepcopy(model.optimizer.state_dict()),
            "pool": list(model.ood_scores_pool),
            "train_info": [x.detach().cpu().clone() for x in model.train_info],
            "python": random.getstate(), "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all()}


def evaluate(model, images, labels):
    """Read-only probe evaluation (E1 definition, generalised to any multiple of 64)."""
    model.eval()
    logits, scores = [], []
    with torch.no_grad():
        for x in images.split(64):
            x = x.cuda()
            _, max_cos = model._compute_routing_features(x)
            prompted = model.model.forward_features(x)
            logits.append(model.model.vit.forward_head(prompted).cpu().numpy())
            scores.append(((1 - max_cos) * 100).cpu().numpy())
    values = np.concatenate(logits)
    all_scores = np.concatenate(scores)
    pool = deque(model.ood_scores_pool, maxlen=512)
    masks = []
    for chunk in np.split(all_scores, len(all_scores) // 64):
        pool.extend(chunk)
        km = KMeans(n_clusters=2, random_state=0, n_init=10).fit(np.asarray(pool).reshape(-1, 1))
        masks.extend(km.predict(chunk.reshape(-1, 1)) == np.argmin(km.cluster_centers_))
    mask = np.asarray(masks, dtype=bool)
    return e0.probe_metrics(values, labels, mask), values, mask


def arm_gradient(model, arm, x_id, y_id, prompt):
    if arm not in ("ORACLE_CE", "ORACLE_ID"):
        return None
    with torch.enable_grad():
        logits = model.model.vit.forward_head(model.model.forward_features(x_id))
        if arm == "ORACLE_CE":
            known = y_id >= 0
            if not bool(known.any()):
                return torch.zeros_like(prompt)
            loss = F.cross_entropy(logits[known], y_id[known])
        else:
            loss = -(logits.softmax(1) * logits.log_softmax(1)).sum(1).mean()
        grad = torch.autograd.grad(loss, prompt)[0].detach()
    if not torch.isfinite(grad).all():
        raise RuntimeError(f"{arm}: non-finite arm gradient")
    return grad


def step(model, arm, batch, ref_mask, cached_logits):
    """One native DOCO forward on `batch` with the arm's gradient swapped in."""
    x, y = batch[0].cuda(), torch.as_tensor(batch[1]).cuda()
    ref = torch.from_numpy(ref_mask.astype(bool))
    rec = {}
    orig_mask, orig_refine, orig_build = (model._predict_id_mask, model._refine_existing_prompt,
                                          model._build_prompt_optimizer)

    def forced_mask(scores, device, eligibility=None):
        own = orig_mask(scores, device, eligibility)  # native FIFO/KMeans side effects preserved
        rec["own_mask"] = own.detach().cpu().numpy().astype(bool)
        return ref.to(device)

    def refine(x_id, raw):
        rec["saved_before"] = model._get_saved_prompt_tensor().detach().cpu().clone()
        rec["x_id"] = x_id
        return orig_refine(x_id, raw)

    def build():
        if arm == "FROZEN":
            optimizer = torch.optim.AdamW([model.model.prompts], lr=model.lr, weight_decay=0.0)
        else:
            optimizer = orig_build()
        prompt = model.model.prompts
        g_arm = arm_gradient(model, arm, rec["x_id"], y[ref.to(y.device)], prompt)

        def hook(native):
            rec["native_grad"] = native.detach().flatten().float().cpu()
            if arm == "NONE":
                total = native
            elif arm == "FROZEN":
                total = torch.zeros_like(native)
            else:
                g = g_arm.to(native)
                n = g.norm()
                total = g * (native.detach().norm() / n) if float(n) > 0 else torch.zeros_like(native)
                rec["arm_grad_norm_raw"] = float(n)
            rec["total_grad"] = total.detach().flatten().float().cpu()
            return total

        prompt.register_hook(hook)
        original_step = optimizer.step

        def counted(*a, **k):
            rec["steps"] = rec.get("steps", 0) + 1
            return original_step(*a, **k)

        optimizer.step = counted
        return optimizer

    model._predict_id_mask, model._refine_existing_prompt, model._build_prompt_optimizer = (
        forced_mask, refine, build)
    try:
        with torch.no_grad():
            output = model(x)
    finally:
        for name in ("_predict_id_mask", "_refine_existing_prompt", "_build_prompt_optimizer"):
            delattr(model, name)
    assert model._predict_id_mask == orig_mask and model._build_prompt_optimizer == orig_build
    if not isinstance(output, tuple) or not np.array_equal(output[4].cpu().numpy(), ref_mask.astype(bool)):
        raise RuntimeError(f"{arm}: forced routed mask not applied")
    if rec.get("steps") != 1:
        raise RuntimeError(f"{arm}: expected exactly one optimizer step, got {rec.get('steps')}")
    live = model.model.prompts.detach().cpu() - rec["saved_before"]
    bitwise = bool(np.array_equal(output[0].detach().cpu().numpy(), cached_logits))
    own_equal = bool(np.array_equal(rec["own_mask"], ref_mask.astype(bool)))
    labels = batch[1]
    routed = ref_mask.astype(bool)
    return {"routed": int(routed.sum()), "routed_known": int((routed & (labels >= 0)).sum()),
            "routed_unknown": int((routed & (labels < 0)).sum()),
            "own_mask_equal_native": own_equal,
            "own_mask_disagreements": int((rec["own_mask"] != routed).sum()),
            "native_grad_norm": float(rec["native_grad"].norm()),
            "arm_grad_norm_raw": rec.get("arm_grad_norm_raw"),
            "total_grad_norm": float(rec["total_grad"].norm()),
            "cos_total_native": float(F.cosine_similarity(rec["total_grad"], rec["native_grad"], dim=0))
            if float(rec["total_grad"].norm()) > 0 else 0.0,
            "live_step_norm": float(live.norm()),
            "native_loss": float(output[3]),
            "logits_bitwise_p1": bitwise}


def execute(domain):
    directory = HERE / "trials" / domain
    if directory.exists():
        raise FileExistsError(f"refusing to overwrite {directory}")
    directory.mkdir(parents=True)
    state = {"status": "STARTED", "domain": domain}
    report(directory / "run_state.json", state)
    t_start = time.perf_counter()
    try:
        index = CORRUPTIONS.index(domain)
        start = WINDOW_START[domain]
        window = list(range(start, start + WINDOW))
        probe_ids = list(range(start + WINDOW, start + WINDOW + PROBE_BATCHES))
        previous = domain_path("places365", index - 1) / "boundary_state.pt"
        initial = json.loads((CACHE / "places365/INITIAL_STATE.json").read_text(encoding="utf-8"))
        e0.DOMAIN, e0.CORRUPTION, e0.OUT = index, domain, directory
        model, cfg = e0.make_model(initial, previous)
        with np.load(domain_path("places365", index) / "samples.npz", allow_pickle=False) as z:
            paths, labels = z["paths"], z["labels"]
            cached_logits, cached_mask = z["logits"].copy(), z["native_routing_mask"].astype(bool)
        transform = e0.p1_build_eval_transform(cfg)

        def cache(b):
            return cached_logits[b * 64:(b + 1) * 64], cached_mask[b * 64:(b + 1) * 64]

        replay = []
        for b in range(start):  # native prefix, must be bitwise P1
            batch = e0.batches(paths, labels, transform, [b])[0]
            row = step(model, "NONE", batch, cache(b)[1], cache(b)[0])
            if not (row["logits_bitwise_p1"] and row["own_mask_equal_native"]):
                raise RuntimeError(f"native prefix batch {b} not bitwise P1")
            replay.append(b)
        state.update({"status": "PREFIX_PASS", "prefix_batches_bitwise": len(replay)})
        report(directory / "run_state.json", state)

        window_batches = e0.batches(paths, labels, transform, window)
        probe = e0.batches(paths, labels, transform, probe_ids)
        probe_images = torch.cat([p[0] for p in probe])
        probe_labels = np.concatenate([p[1] for p in probe])
        probe_names = {os.path.basename(p) for q in probe for p in q[2]}
        window_names = {os.path.basename(p) for q in window_batches for p in q[2]}
        assert len(probe_names) == len(probe_labels) == PROBE_BATCHES * 64
        assert not probe_names & window_names
        snap = snapshot(model)
        torch.save(snap, directory / "window_start_state.pt")
        state.update({"window": window, "probe_batches": probe_ids,
                      "probe_known": int((probe_labels >= 0).sum()),
                      "probe_unknown": int((probe_labels < 0).sum()),
                      "pre_prompt_sha256": e0.tensor_hash(snap["stats"][2])})
        report(directory / "run_state.json", state)

        restore(model, cfg, snap)
        pre_metrics, pre_logits, pre_mask = evaluate(model, probe_images, probe_labels)
        arrays = {"labels": probe_labels, "pre_logits": pre_logits, "pre_mask": pre_mask}
        step_rows, eval_rows = [], [{"domain": domain, "arm": "ALL", "after_steps": 0, **pre_metrics}]
        for arm in ARMS:
            restore(model, cfg, snap)
            assert e0.tensor_hash(model._get_saved_prompt_tensor()) == state["pre_prompt_sha256"]
            state["current_arm"] = arm
            report(directory / "run_state.json", state)
            t0 = time.perf_counter()
            torch.cuda.reset_peak_memory_stats()
            for k, (b, batch) in enumerate(zip(window, window_batches), start=1):
                logits_b, mask_b = cache(b)
                row = step(model, arm, batch, mask_b, logits_b)
                row.update({"domain": domain, "arm": arm, "batch": b, "step": k})
                step_rows.append(row)
                if arm == "NONE" and not (row["logits_bitwise_p1"] and row["own_mask_equal_native"]):
                    raise RuntimeError(f"NONE window batch {b} not bitwise P1")
                if k in EVAL_AFTER:
                    metrics, logits_p, mask_p = evaluate(model, probe_images, probe_labels)
                    eval_rows.append({"domain": domain, "arm": arm, "after_steps": k, **metrics})
                    arrays[f"{arm}_{k}_logits"] = logits_p
                    arrays[f"{arm}_{k}_mask"] = mask_p
                    report(directory / "progress.json", {"evals": eval_rows})
            state[f"{arm}_runtime_s"] = time.perf_counter() - t0
            state[f"{arm}_cuda_peak_mib"] = torch.cuda.max_memory_allocated() / 1024 ** 2
        none_norms = {r["step"]: r["live_step_norm"] for r in step_rows if r["arm"] == "NONE"}
        worst = 0.0
        for r in step_rows:
            if r["arm"] in ("ORACLE_CE", "ORACLE_ID"):
                dev = abs(r["live_step_norm"] / none_norms[r["step"]] - 1)
                worst = max(worst, dev)
        state["max_step_norm_rel_dev_vs_none"] = worst
        if worst > NORM_TOL:
            raise RuntimeError(f"step norm deviates {worst:.4f} > {NORM_TOL} from NONE")
        np.savez_compressed(directory / "probe_outputs.npz", **arrays)
        for name, rows in (("steps.csv", step_rows), ("evals.csv", eval_rows)):
            with (directory / name).open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[-1]))
                writer.writeheader()
                writer.writerows(rows)
        state.update({"status": "EXECUTED", "current_arm": None, "elapsed_s": time.perf_counter() - t_start,
                      "none_window_bitwise_p1": all(r["logits_bitwise_p1"] for r in step_rows if r["arm"] == "NONE")})
        report(directory / "run_state.json", state)
        return eval_rows
    except Exception as error:
        report_failure(directory / "run_state.json", state, error)
        raise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--domain", required=True, choices=tuple(WINDOW_START))
    rows = execute(parser.parse_args().domain)
    for r in rows:
        print(r["arm"], r["after_steps"], {k: round(v, 4) for k, v in r.items() if isinstance(v, float)})


if __name__ == "__main__":
    main()
