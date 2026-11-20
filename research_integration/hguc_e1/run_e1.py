"""Source-only rival-margin gradient ablation on frozen E0/P1 branch states."""
import argparse
import copy
import csv
import hashlib
import json
import math
import random
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import timm
from PIL import Image
from sklearn.cluster import KMeans

from research_integration.hguc_e0 import update_e0 as e0
from research_integration.hguc_e0.run_e0 import CACHE, DATA, HERE as E0, domain_path, sha
from research_integration.hguc_e0.serialization import report, report_failure
from research_integration.hguc_e1.anchors import margin_diagnostic, margin_risk, source_margin, verify_source_assets

HERE = Path(__file__).resolve().parent
CONDITIONS = {
    "glass_blur": (4, 3, 20, E0),
    "defocus_blur": (3, 1, 40, E0 / "trials/defocus_40"),
    "shot_noise": (1, 3, 60, E0 / "trials/shot_60"),
}
ARMS = ("A0", "A2", "A3", "A4", "A1")


def same(a, b):
    if torch.is_tensor(a):
        return torch.is_tensor(b) and torch.equal(a.detach().cpu(), b.detach().cpu())
    if isinstance(a, np.ndarray):
        return isinstance(b, np.ndarray) and np.array_equal(a, b)
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, (tuple, list)):
        return isinstance(b, type(a)) and len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    return a == b


def restore(model, cfg, snapshot):
    model.model.prompts = torch.nn.Parameter(snapshot["prompt"].cuda().clone())
    model.optimizer = e0.setup_optimizer([model.model.prompts], cfg)
    model.optimizer.load_state_dict(copy.deepcopy(snapshot["optimizer"]))
    model.adapted_prompt_stats = [x.clone() for x in snapshot["stats"]]
    model.ood_scores_pool = deque(snapshot["pool"], maxlen=512)
    model.train_info = tuple(x.clone() for x in snapshot["train_info"])
    random.setstate(snapshot["python"])
    np.random.set_state(snapshot["numpy"])
    torch.set_rng_state(snapshot["torch"])
    torch.cuda.set_rng_state_all(snapshot["cuda"])
    assert e0.tensor_hash(model._get_saved_prompt_tensor()) == e0.tensor_hash(snapshot["stats"][2])
    assert list(model.ood_scores_pool) == snapshot["pool"]
    assert all(torch.equal(x.cpu(), y) for x, y in zip(model.train_info, snapshot["train_info"]))
    assert same(model.optimizer.state_dict(), snapshot["optimizer"])
    assert random.getstate() == snapshot["python"]
    assert same(np.random.get_state(), snapshot["numpy"])
    assert torch.equal(torch.get_rng_state(), snapshot["torch"])
    assert all(torch.equal(x, y) for x, y in zip(torch.cuda.get_rng_state_all(), snapshot["cuda"]))
    model.eval()


def probe_data(paths, labels, cfg, start, expected_hash):
    loaded = e0.batches(paths, labels, e0.p1_build_eval_transform(cfg), range(start, start + 8))
    all_rows = [(image[i], int(label[i]), path[i]) for image, label, path in loaded for i in range(64)]
    known = [row for row in all_rows if row[1] >= 0][:128]
    unknown = [row for row in all_rows if row[1] < 0][:128]
    assert len(known) == len(unknown) == 128
    selected = {row[2] for row in known + unknown}
    ordered = [row for row in all_rows if row[2] in selected]
    assert len(ordered) == len(selected) == 256
    digest = hashlib.sha256("\n".join(row[2] for row in ordered).encode()).hexdigest()
    assert digest == expected_hash
    return torch.stack([x for x, _, _ in ordered]), np.asarray([y for _, y, _ in ordered]), selected


def evaluate(model, images, labels):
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
    pool = deque(model.ood_scores_pool, maxlen=512)
    masks = []
    for scores_batch in np.split(np.concatenate(scores), 4):
        pool.extend(scores_batch)
        km = KMeans(n_clusters=2, random_state=0, n_init=10).fit(np.asarray(pool).reshape(-1, 1))
        masks.extend(km.predict(scores_batch.reshape(-1, 1)) == np.argmin(km.cluster_centers_))
    return e0.probe_metrics(values, labels, np.asarray(masks, dtype=bool))


def source_tensors(model, assets):
    config = timm.data.resolve_model_data_config(model.model.vit)
    assert tuple(config["mean"]) == tuple(config["std"]) == (.5, .5, .5)
    transform = timm.data.create_transform(**config, is_training=False)
    images = []
    for row in assets["selected"]:
        with Image.open(row["path"]).convert("RGB") as image:
            images.append(transform(image))
    source = torch.stack(images).cuda()
    raw = torch.tensor(assets["raw_features"], device="cuda")
    prototypes = torch.tensor(assets["prototypes"], device="cuda")
    rivals = assets["rivals"]
    correct = prototypes[assets["class_indices"]]
    refs = {name: source_margin(raw, correct, prototypes[choices]).detach()
            for name, choices in rivals.items()}
    return source, prototypes, correct, refs


def source_readout(model, source, prototypes, correct, refs, rivals):
    with torch.no_grad():
        features = model.model.forward_features(source)
        return {name: margin_diagnostic(features, correct, prototypes[choices], refs[name])
                for name, choices in rivals.items()}


def load_inputs(domain, directory):
    index, branch, probe_start, old = CONDITIONS[domain]
    past = json.loads((old / "E0_UPDATE_PREFLIGHT.json").read_text(encoding="utf-8"))
    assert past["status"] == "EXECUTED" and past["branch_batch"] == branch
    assert past["heldout_known"] == past["heldout_unknown"] == 128
    assert len(past["prefix_parity"]) == branch and all(x["logit_bitwise"] for x in past["prefix_parity"])
    previous = domain_path("places365", index - 1) / "boundary_state.pt"
    initial = json.loads((CACHE / "places365/INITIAL_STATE.json").read_text(encoding="utf-8"))
    checkpoint = Path(past["pre_intervention_checkpoint"])
    assert sha(checkpoint) == past["pre_intervention_checkpoint_sha256"]
    snapshot = torch.load(checkpoint, map_location="cpu", weights_only=False)
    e0.DOMAIN, e0.CORRUPTION, e0.OUT = index, domain, directory
    model, cfg = e0.make_model(initial, previous)
    restore(model, cfg, snapshot)
    with np.load(domain_path("places365", index) / "samples.npz", allow_pickle=False) as z:
        paths, labels = z["paths"], z["labels"]
        cached_logits = z["logits"][branch * 64:(branch + 1) * 64].copy()
    update = e0.batches(paths, labels, e0.p1_build_eval_transform(cfg), [branch])[0]
    probe_images, probe_labels, probe_paths = probe_data(paths, labels, cfg, probe_start, past["heldout_probe_sha256"])
    assert not {str(x) for x in update[2]} & probe_paths
    pre = e0.pre_branch(model, update)
    assert np.array_equal(pre["native"].astype(int), np.asarray(past["pre_native_mask_by_position"]))
    assert int(pre["native"].sum()) == len(past["selections"]["NATIVE"])
    restore(model, cfg, snapshot)
    return model, cfg, snapshot, update, probe_images, probe_labels, past, cached_logits


def execute(domain):
    if domain not in CONDITIONS:
        raise ValueError("unknown E1 domain")
    directory = HERE / "trials" / domain
    if directory.exists():
        raise FileExistsError(f"refusing to overwrite {directory}")
    directory.mkdir(parents=True)
    state = {"status": "STARTED", "domain": domain, "arms_completed": 0}
    report(directory / "preflight.json", state)
    started = time.perf_counter()
    try:
        assets = verify_source_assets()
        model, cfg, snapshot, update, probe_images, probe_labels, past, cached_logits = load_inputs(domain, directory)
        source, prototypes, correct, refs = source_tensors(model, assets)
        rivals = assets["rivals"]
        restore(model, cfg, snapshot)
        pre_metrics = evaluate(model, probe_images, probe_labels)
        before_source = source_readout(model, source, prototypes, correct, refs, rivals)
        native_mask = np.asarray(past["pre_native_mask_by_position"], dtype=bool)
        initial_prompt = snapshot["stats"][2].detach().cpu().clone()
        state.update({"status": "PREFLIGHT_PASS", "checkpoint_sha256": past["pre_intervention_checkpoint_sha256"],
                      "e0_probe_sha256": past["heldout_probe_sha256"],
                      "branch_batch": past["branch_batch"], "native_admitted": int(native_mask.sum()),
                      "pre_prompt_sha256": e0.tensor_hash(initial_prompt),
                      "source_classes": assets["class_indices"], "rivals": rivals,
                      "source_hashes": assets["source_hashes"],
                      "source_images": assets["selected"],
                      "real_shuffled_different": sum(a != b for a, b in zip(rivals["hier"], rivals["shuffled"]))})
        report(directory / "preflight.json", state)
        rows, native_gradient, a3_live_norm = [], None, None
        for arm in ARMS:
            restore(model, cfg, snapshot)
            pre_arm = directory / f"pre_{arm}.pt"
            torch.save(snapshot, pre_arm)
            state["current_arm"] = arm
            report(directory / "preflight.json", state)
            t0 = time.perf_counter()
            torch.cuda.reset_peak_memory_stats()
            record = {}
            original_build = model._build_prompt_optimizer

            def instrumented_optimizer():
                optimizer = original_build()
                prompt = model.model.prompts
                risk_arm = {"A2": "flat", "A3": "hier", "A4": "shuffled"}.get(arm)
                if risk_arm is not None:
                    with torch.enable_grad():
                        features = model.model.forward_features(source)
                        risk = margin_risk(features, correct, prototypes[rivals[risk_arm]], refs[risk_arm])
                        src_grad = torch.autograd.grad(risk, prompt)[0].detach()
                    if not torch.isfinite(src_grad).all() or float(src_grad.norm()) <= 1e-12:
                        raise RuntimeError(f"{arm}: zero or non-finite actual prompt source gradient")
                    record["source_risk"] = float(risk.detach())
                    record["source_grad"] = src_grad.cpu().clone()

                def on_backward(native):
                    record["native_grad"] = native.detach().cpu().clone()
                    if risk_arm is None:
                        total = native
                        record["weight"] = 0.0
                    else:
                        weight = 0.25 * native.detach().norm() / record["source_grad"].to(native).norm()
                        total = native + weight * record["source_grad"].to(native)
                        record["weight"] = float(weight.detach())
                    record["total_grad"] = total.detach().cpu().clone()
                    return total

                prompt.register_hook(on_backward)
                original_step = optimizer.step

                def counted_step(*args, **kwargs):
                    record["steps"] = record.get("steps", 0) + 1
                    return original_step(*args, **kwargs)

                optimizer.step = counted_step
                return optimizer

            model._build_prompt_optimizer = instrumented_optimizer
            try:
                with torch.no_grad():
                    output = model(update[0].cuda())
            finally:
                model._build_prompt_optimizer = original_build
            if not isinstance(output, tuple) or not np.array_equal(output[4].cpu().numpy(), native_mask):
                raise RuntimeError(f"{arm}: native admission mask changed")
            if arm == "A0" and not np.array_equal(output[0].detach().cpu().numpy(), cached_logits):
                raise RuntimeError("A0 output is not bitwise equal to P1 cached native branch logits")
            if arm == "A0":
                state["a0_cached_logits_bitwise"] = True
            if record.get("steps") != 1 or not torch.isfinite(output[3]).all():
                raise RuntimeError(f"{arm}: invalid native loss or optimizer step count")
            native_grad = record["native_grad"].flatten().float()
            total_grad = record["total_grad"].flatten().float()
            if arm == "A0":
                native_gradient = native_grad.clone()
            if not torch.equal(native_grad, native_gradient):
                raise RuntimeError(f"{arm}: target-native gradient changed before source intervention")
            live_step = model.model.prompts.detach().cpu() - initial_prompt
            raw_live_norm = float(live_step.norm())
            if arm == "A3":
                a3_live_norm = raw_live_norm
            if arm == "A1":
                if a3_live_norm is None or raw_live_norm <= 0:
                    raise RuntimeError("A1 requires finite A3 live step norm")
                scaled = initial_prompt + live_step * (a3_live_norm / raw_live_norm)
                model.model.prompts.data.copy_(scaled.cuda())
                model.adapted_prompt_stats[2] = scaled.clone()
            live_norm = float((model.model.prompts.detach().cpu() - initial_prompt).norm())
            saved_norm = float((model._get_saved_prompt_tensor().detach().cpu() - initial_prompt).norm())
            after = evaluate(model, probe_images, probe_labels)
            after_source = source_readout(model, source, prototypes, correct, refs, rivals)
            row = {"domain": domain, "arm": arm, "branch_batch": past["branch_batch"],
                   "native_admitted": int(native_mask.sum()),
                   "native_known_admitted": int((native_mask & (update[1] >= 0)).sum()),
                   "native_unknown_admitted": int((native_mask & (update[1] < 0)).sum()),
                   "optimizer_steps": record["steps"], "pre_checkpoint_sha256": sha(pre_arm),
                   "probe_sha256": past["heldout_probe_sha256"],
                   "pre_prompt_sha256": e0.tensor_hash(initial_prompt),
                   "post_prompt_sha256": e0.tensor_hash(model._get_saved_prompt_tensor()),
                   "native_grad_norm": float(native_grad.norm()),
                   "source_grad_norm": float(record["source_grad"].norm()) if "source_grad" in record else 0.,
                   "source_risk": record.get("source_risk"), "source_weight": record["weight"],
                   "total_grad_norm": float(total_grad.norm()),
                   "total_grad_cosine_native": float(F.cosine_similarity(total_grad, native_gradient.flatten().float(), dim=0)),
                   "raw_live_step_norm": raw_live_norm, "live_step_norm": live_norm,
                   "saved_ema_step_norm": saved_norm, "posthoc_norm_rescale": arm == "A1",
                   "runtime_s": time.perf_counter() - t0,
                   "cuda_peak_mib": torch.cuda.max_memory_allocated() / 1024**2,
                   "outcome": "PASS"}
            for key in pre_metrics:
                row[f"pre_{key}"] = pre_metrics[key]
                row[f"post_{key}"] = after[key]
                row[f"delta_{key}"] = after[key] - pre_metrics[key]
            for risk in ("hier", "flat", "shuffled"):
                for metric in ("violations", "mean_shortfall", "mean_margin"):
                    row[f"pre_{risk}_{metric}"] = before_source[risk][metric]
                    row[f"post_{risk}_{metric}"] = after_source[risk][metric]
            rows.append(row)
            state["arms_completed"] = len(rows)
            report(directory / "progress.json", {"status": "IN_PROGRESS", "rows": rows})
        with (directory / "results.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        state.update({"status": "EXECUTED", "current_arm": None,
                      "elapsed_s": time.perf_counter() - started})
        report(directory / "preflight.json", state)
        report(directory / "progress.json", {"status": "EXECUTED", "rows": rows})
        return rows
    except Exception as error:
        report_failure(directory / "preflight.json", state, error)
        raise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--domain", required=True, choices=tuple(CONDITIONS))
    args = parser.parse_args()
    rows = execute(args.domain)
    print(json.dumps([{"domain": row["domain"], "arm": row["arm"],
                       "delta_h": row["delta_h_score_entropy"],
                       "delta_auroc": row["delta_auroc_entropy"],
                       "delta_fa_u": row["delta_fa_u"],
                       "gradient_cosine": row["total_grad_cosine_native"]} for row in rows], indent=2))


if __name__ == "__main__":
    main()
