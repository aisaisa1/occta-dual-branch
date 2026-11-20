"""UHR-P3b: label-free matched-capacity admission (hierarchy x geometry x utility) over 20 continual batches.

See PROTOCOL.md. Per window batch: compute label-free evidence with the arm's own saved prompt (the same
forward DOCO routing performs), select exactly K_t = cached P1 native count images, force that mask, and
take the native DOCO step. Labels are read only to log composition after selection.
"""
import argparse
import csv
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from research_integration.hguc_e0 import update_e0 as e0
from research_integration.hguc_e0.run_e0 import CACHE, CORRUPTIONS, domain_path
from research_integration.hguc_e0.serialization import report, report_failure
from research_integration.hguc_e1.run_e1 import restore
from research_integration.oracle_ub.run_ub import evaluate, snapshot, step
from research_integration.utility_hierarchical_routing.p3b_core.admission_rules import select

HERE = Path(__file__).resolve().parent
POOL = Path(r"D:\audit\visual_cluster_audit\embeddings\native_source_prototype.npy")
WINDOW, PROBE_BATCHES = 20, 16
LAYOUT = {"glass_blur": 0, "defocus_blur": 20, "shot_noise": 20,          # DEV
          "gaussian_noise": 20, "motion_blur": 20, "zoom_blur": 20, "frost": 20}  # VAL
RULES = ("NATIVE", "RANDOM_K", "CONF_K", "GEO_K", "HIER_K", "GH_K", "GFLAT_K", "GSHUF_K", "GHU_K", "GU_K")
EVAL_AFTER = (10, 20)


class Evidence:
    def __init__(self, cal):
        self.cal = cal
        self.L = np.load(HERE / "L.npy")
        self.Ls = np.load(HERE / "L_shuf.npy")
        self.group3 = np.load(HERE / "group3.npy")
        pool = torch.tensor(np.load(POOL), device="cuda")
        self.pool = F.normalize(pool, dim=1)

    def hier_k(self, p, L, tau):
        top = p.argmax(1)
        rows = L[top]
        km = self.cal["kmax"]
        masses = np.stack([(p * (rows <= k)).sum(1) for k in range(km + 1)], 1)
        over = masses > tau
        return np.where(over.any(1), over.argmax(1), km)

    def __call__(self, model, x):
        with torch.no_grad():
            model._load_saved_prompt_into_model()
            raw = model.model.forward_raw_features(x)[:, 0]
            logits = model.model.vit.forward_head(model.model.forward_features(x))
            support = (F.normalize(raw, dim=1) @ self.pool.T).topk(10, dim=1).values.mean(1).cpu().numpy()
        p = logits.double().softmax(1).cpu().numpy()
        flat = (p >= 1 - self.cal["tau"]["FLAT"]).sum(1)
        pred = p.argmax(1)
        return {"support": support, "msp": p.max(1), "pred": pred, "group3": self.group3[pred],
                "hk": self.hier_k(p, self.L, self.cal["tau"]["HIER"]),
                "shk": self.hier_k(p, self.Ls, self.cal["tau"]["SHUF"]),
                "flat": np.where(flat == 0, 1001, flat)}


def execute(domain, rules, tag, rng_offset=0):
    directory = HERE / tag / domain
    if directory.exists():
        raise FileExistsError(f"refusing to overwrite {directory}")
    directory.mkdir(parents=True)
    cal = json.loads((HERE / "source_calibration.json").read_text(encoding="utf-8"))
    assert cal["uses_target_data"] is False
    state = {"status": "STARTED", "domain": domain, "experiment": "UHR-P3b", "rules": list(rules), "tag": tag}
    report(directory / "run_state.json", state)
    t_start = time.perf_counter()
    try:
        index, start = CORRUPTIONS.index(domain), LAYOUT[domain]
        window = list(range(start, start + WINDOW))
        probe_ids = list(range(start + WINDOW, start + WINDOW + PROBE_BATCHES))
        initial = json.loads((CACHE / "places365/INITIAL_STATE.json").read_text(encoding="utf-8"))
        e0.DOMAIN, e0.CORRUPTION, e0.OUT = index, domain, directory
        model, cfg = e0.make_model(initial, domain_path("places365", index - 1) / "boundary_state.pt")
        with np.load(domain_path("places365", index) / "samples.npz", allow_pickle=False) as z:
            paths, labels = z["paths"], z["labels"]
            cl, cm = z["logits"].copy(), z["native_routing_mask"].astype(bool)
        tf = e0.p1_build_eval_transform(cfg)
        sl = lambda b: slice(b * 64, (b + 1) * 64)  # noqa: E731
        for b in range(start):
            r = step(model, "NONE", e0.batches(paths, labels, tf, [b])[0], cm[sl(b)], cl[sl(b)])
            if not (r["logits_bitwise_p1"] and r["own_mask_equal_native"]):
                raise RuntimeError(f"native prefix batch {b} not bitwise P1")
        evidence = Evidence(cal)
        wb = e0.batches(paths, labels, tf, window)
        probe = e0.batches(paths, labels, tf, probe_ids)
        pimg, plab = torch.cat([p[0] for p in probe]), np.concatenate([p[1] for p in probe])
        names = lambda bs: {os.path.basename(p) for q in bs for p in q[2]}  # noqa: E731
        assert not names(probe) & names(wb) and len(names(probe)) == len(plab)
        snap = snapshot(model)
        state.update({"status": "PREFIX_PASS", "prefix_batches_bitwise": start, "window": window, "probe_batches": probe_ids,
                      "pre_prompt_sha256": e0.tensor_hash(snap["stats"][2]), "source_calibration": cal})
        report(directory / "run_state.json", state)
        restore(model, cfg, snap)
        pre, pl, pm = evaluate(model, pimg, plab)
        arrays = {"labels": plab, "pre_logits": pl, "pre_mask": pm}
        steps_rows, evals = [], [{"domain": domain, "arm": "PRE", "after_steps": 0, **pre}]
        for rule in rules:
            restore(model, cfg, snap)
            state["current_arm"] = rule
            report(directory / "run_state.json", state)
            t0 = time.perf_counter()
            torch.cuda.reset_peak_memory_stats()
            rng = np.random.default_rng(5000 + 100000 * rng_offset)
            for k, (b, batch) in enumerate(zip(window, wb), start=1):
                x = batch[0].cuda()
                ev = evidence(model, x)  # label-free, arm's own state
                native = cm[sl(b)]
                kt = int(native.sum())
                if rule == "NATIVE":
                    mask, n_elig = native.copy(), kt
                else:
                    idx, n_elig = select(rule, kt, ev, cal, rng)
                    mask = np.zeros(64, dtype=bool)
                    mask[idx] = True
                assert int(mask.sum()) == kt
                row = step(model, "NONE", batch, mask, cl[sl(b)])
                y = batch[1]
                kn = mask & (y >= 0)
                wrong_leaf = kn & (ev["pred"] != np.where(y >= 0, y, -1))
                row.update({"domain": domain, "arm": rule, "batch": b, "step": k, "native_k": kt, "admitted": int(mask.sum()),
                            "eligible_used": int(n_elig), "fallback_fill": int(kt - n_elig),
                            "admitted_known": int(kn.sum()), "admitted_unknown": int((mask & (y < 0)).sum()),
                            "admitted_known_wrong_leaf": int(wrong_leaf.sum()),
                            "distinct_true_classes": int(len(np.unique(y[kn]))),
                            "distinct_groups3": int(len(np.unique(ev["group3"][mask]))),
                            "mean_support": float(ev["support"][mask].mean()), "mean_msp": float(ev["msp"][mask].mean()),
                            "overlap_native": int((mask & native).sum())})
                steps_rows.append(row)
                if rule == "NATIVE" and not (row["logits_bitwise_p1"] and row["own_mask_equal_native"]):
                    raise RuntimeError(f"NATIVE window batch {b} not bitwise P1 (evidence forward must be state-neutral)")
                if k in EVAL_AFTER:
                    m, lg, mk = evaluate(model, pimg, plab)
                    evals.append({"domain": domain, "arm": rule, "after_steps": k, **m})
                    arrays[f"{rule}_{k}_logits"], arrays[f"{rule}_{k}_mask"] = lg, mk
                    report(directory / "progress.json", {"evals": evals})
            state[f"{rule}_runtime_s"] = time.perf_counter() - t0
            state[f"{rule}_cuda_peak_mib"] = torch.cuda.max_memory_allocated() / 1024 ** 2
        np.savez_compressed(directory / "probe_outputs.npz", **arrays)
        for name, rows in (("steps.csv", steps_rows), ("evals.csv", evals)):
            with (directory / name).open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[-1]))
                w.writeheader()
                w.writerows(rows)
        state.update({"status": "EXECUTED", "current_arm": None, "elapsed_s": time.perf_counter() - t_start,
                      "native_window_bitwise_p1": all(r["logits_bitwise_p1"] for r in steps_rows if r["arm"] == "NATIVE")})
        report(directory / "run_state.json", state)
    except Exception as error:
        report_failure(directory / "run_state.json", state, error)
        raise


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", required=True, choices=tuple(LAYOUT))
    ap.add_argument("--rules", nargs="+", default=list(RULES), choices=RULES)
    ap.add_argument("--tag", default="dev")
    ap.add_argument("--rng-offset", type=int, default=0)
    a = ap.parse_args()
    execute(a.domain, tuple(a.rules), a.tag, a.rng_offset)
