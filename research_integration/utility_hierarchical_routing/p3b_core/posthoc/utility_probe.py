"""E0024 post-hoc: does set diversity (or hierarchy) predict one-step held-out update utility? Exploratory.

Walk the NATIVE P1 trajectory (bitwise) through the DEV window. At every other window batch, from that
identical state, apply ONE native DOCO step with each candidate admission set of size K_t and measure the
held-out probe change V = H(after) - H(state). Candidate sets: the frozen label-free rules (GH, GHU, GEO, GU,
CONF, GFLAT, GSHUF, HIER, NATIVE) and 6 uniformly random K_t-subsets (seed 7000+10*batch+j). Labels are used
only for the held-out metric and for composition description.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from research_integration.hguc_e0 import update_e0 as e0
from research_integration.hguc_e0.run_e0 import CACHE, CORRUPTIONS, domain_path
from research_integration.hguc_e1.run_e1 import restore
from research_integration.oracle_ub.run_ub import evaluate, snapshot, step
from research_integration.utility_hierarchical_routing.p3b_core.admission_rules import select
from research_integration.utility_hierarchical_routing.p3b_core.run_p3b import LAYOUT, WINDOW, Evidence

P3B = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
RULE_SETS = ("GH_K", "GHU_K", "GEO_K", "GU_K", "CONF_K", "GFLAT_K", "GSHUF_K", "HIER_K")
N_RANDOM = 6


def describe(mask, ev, y, native):
    g = ev["group3"][mask]
    _, counts = np.unique(g, return_counts=True)
    p = counts / counts.sum()
    kn = mask & (y >= 0)
    return {"distinct_groups3": int(len(counts)), "group_entropy": float(-(p * np.log(p)).sum()),
            "distinct_pred_leaves": int(len(np.unique(ev["pred"][mask]))), "mean_support": float(ev["support"][mask].mean()),
            "mean_msp": float(ev["msp"][mask].mean()), "unknown": int((mask & (y < 0)).sum()), "known": int(kn.sum()),
            "known_wrong_leaf": int((kn & (ev["pred"] != np.where(y >= 0, y, -1))).sum()),
            "overlap_native": int((mask & native).sum())}


def main(domain):
    out = HERE / "utility_probe" / domain
    if out.exists():
        raise FileExistsError(out)
    out.mkdir(parents=True)
    cal = json.loads((P3B / "source_calibration.json").read_text(encoding="utf-8"))
    index, start = CORRUPTIONS.index(domain), LAYOUT[domain]
    window = list(range(start, start + WINDOW))
    initial = json.loads((CACHE / "places365/INITIAL_STATE.json").read_text(encoding="utf-8"))
    e0.DOMAIN, e0.CORRUPTION, e0.OUT = index, domain, out
    model, cfg = e0.make_model(initial, domain_path("places365", index - 1) / "boundary_state.pt")
    with np.load(domain_path("places365", index) / "samples.npz", allow_pickle=False) as z:
        paths, labels = z["paths"], z["labels"]
        cl, cm = z["logits"].copy(), z["native_routing_mask"].astype(bool)
    tf = e0.p1_build_eval_transform(cfg)
    sl = lambda b: slice(b * 64, (b + 1) * 64)  # noqa: E731
    for b in range(start):
        assert step(model, "NONE", e0.batches(paths, labels, tf, [b])[0], cm[sl(b)], cl[sl(b)])["logits_bitwise_p1"]
    evidence = Evidence(cal)
    wb = e0.batches(paths, labels, tf, window)
    probe = e0.batches(paths, labels, tf, list(range(start + WINDOW, start + WINDOW + 16)))
    pimg, plab = torch.cat([p[0] for p in probe]), np.concatenate([p[1] for p in probe])
    rows = []
    for k, (b, batch) in enumerate(zip(window, wb), start=1):
        native = cm[sl(b)]
        kt = int(native.sum())
        if k % 2 == 1:
            snap = snapshot(model)
            ev = evidence(model, batch[0].cuda())
            restore(model, cfg, snap)
            base, _, _ = evaluate(model, pimg, plab)
            sets = {"NATIVE": native.copy()}
            for r in RULE_SETS:
                idx, _ = select(r, kt, ev, cal, None)
                sets[r] = np.isin(np.arange(64), idx)
            for j in range(N_RANDOM):
                sets[f"RANDOM_{j}"] = np.isin(np.arange(64), np.random.default_rng(7000 + 10 * b + j).choice(64, kt, replace=False))
            with torch.no_grad():  # logging only (H2 reuse): top-20 class probabilities at this state
                model._load_saved_prompt_into_model()
                pr = model.model.vit.forward_head(model.model.forward_features(batch[0].cuda())).double().softmax(1)
                tp, ti = pr.topk(20, dim=1)
            restore(model, cfg, snap)
            np.savez_compressed(out / f"state_b{b}.npz", labels=batch[1], native=native, top20_p=tp.cpu().numpy(),
                                top20_i=ti.cpu().numpy(), support=ev["support"], msp=ev["msp"], hk=ev["hk"],
                                **{f"set_{n}": m for n, m in sets.items()})
            for name, mask in sets.items():
                restore(model, cfg, snap)
                step(model, "NONE", batch, mask, cl[sl(b)])
                after, _, _ = evaluate(model, pimg, plab)
                rows.append({"domain": domain, "batch": b, "step": k, "set": name, "k": kt,
                             **describe(mask, ev, batch[1], native),
                             **{f"d_{m}": float(after[m] - base[m]) for m in ("h_score_entropy", "acc", "auroc_entropy", "fa_u")},
                             "base_h": float(base["h_score_entropy"])})
            restore(model, cfg, snap)
        r = step(model, "NONE", batch, native, cl[sl(b)])  # continue the NATIVE trajectory
        assert r["logits_bitwise_p1"], f"native trajectory broken at batch {b}"
        with (out / "utility_rows.csv").open("w", newline="", encoding="utf-8") as f:
            if rows:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
    print(domain, len(rows), "rows")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", required=True, choices=("shot_noise", "defocus_blur", "glass_blur"))
    main(ap.parse_args().domain)
