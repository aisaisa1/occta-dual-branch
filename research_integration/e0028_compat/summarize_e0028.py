"""E0028 VAL summary under the frozen VAL_PROTOCOL_GEO_K.md criteria (written before any VAL outcome was inspected).

Metrics are the frozen E0021 definitions (oracle_ub.summarize_ub.per_sample/metrics). The uncertainty is a paired stratified
probe bootstrap: B = 10,000, known and unknown probe images resampled separately, the same draws for every arm of a domain.
Macro = mean over the 4 VAL domains. RANDOM_K = mean of the three registered runs (rng offsets 0, 1, 2), averaged per
bootstrap draw.

Pre-registered criteria (all at 20 steps, macro over 4 domains):
  C1  GEO_K - NATIVE dH >= +0.5 pp and paired bootstrap 95% CI lower bound > 0
  C2  GEO_K above CONF_K and above the mean of the three RANDOM_K runs (point estimates)
  C3  GEO_K - NATIVE dFA_U <= +2.0 pp (ACC and AUROC reported separately)
  C4  per-domain direction reported for every domain; no domain dropped
VALIDATED iff C1-C4 hold. NOT VALIDATED if all 4 domains executed with parity and any of C1-C3 fails. BLOCKED/INCONCLUSIVE if any
domain is missing or failed parity (C4 cannot be met).
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

from research_integration.oracle_ub.summarize_ub import metrics, per_sample
from research_integration.utility_hierarchical_routing import update_tracker as T
from research_integration.utility_hierarchical_routing.backfill import AUROC_DEF

P3B = Path(__file__).resolve().parents[1] / "utility_hierarchical_routing" / "p3b_core"
OUT = Path(__file__).resolve().parent / "results"
DOMAINS = ("gaussian_noise", "motion_blur", "zoom_blur", "frost")
ARMS = ("NATIVE", "CONF_K", "GEO_K", "GH_K")
RANDOM_TAGS = ("val", "val_rng1", "val_rng2")
PRIMARY, B, SEED = 20, 10_000, 20261128
METRICS = ("h", "acc", "auroc", "fa_u", "fr_s")
CONTRASTS = [("GEO_K", "NATIVE"), ("GEO_K", "RANDOM_K"), ("GEO_K", "CONF_K"), ("GEO_K", "GH_K"), ("RANDOM_K", "NATIVE"),
             ("CONF_K", "NATIVE"), ("GH_K", "NATIVE")]


def load_runs():
    runs, status = {}, {}
    for d in DOMAINS:
        for tag in RANDOM_TAGS:
            st_path = P3B / tag / d / "run_state.json"
            if not st_path.exists():
                status[(d, tag)] = "MISSING"
                continue
            st = json.loads(st_path.read_text(encoding="utf-8"))
            ok = st.get("status") == "EXECUTED" and st.get("prefix_batches_bitwise") == 20
            if tag == "val":
                ok = ok and bool(st.get("native_window_bitwise_p1"))
            status[(d, tag)] = "EXECUTED_PARITY_PASS" if ok else f"FAILED:{st.get('status')}"
            if ok:
                runs[(d, tag)] = (st, np.load(P3B / tag / d / "probe_outputs.npz"),
                                  list(csv.DictReader(open(P3B / tag / d / "steps.csv", encoding="utf-8"))))
    return runs, status


def main():
    OUT.mkdir(exist_ok=True)
    runs, status = load_runs()
    complete = all(v == "EXECUTED_PARITY_PASS" for v in status.values()) and len(status) == len(DOMAINS) * len(RANDOM_TAGS)
    rng = np.random.default_rng(SEED)
    point, boot, budget = {}, {}, {}
    for d in DOMAINS:
        if not all((d, t) in runs for t in RANDOM_TAGS):
            continue
        z0 = runs[(d, "val")][1]
        lab = z0["labels"]
        for t in RANDOM_TAGS[1:]:
            assert np.array_equal(runs[(d, t)][1]["labels"], lab) and np.array_equal(runs[(d, t)][1]["pre_logits"], z0["pre_logits"])
        kn, un = np.flatnonzero(lab >= 0), np.flatnonzero(lab < 0)
        draws = [(rng.choice(kn, len(kn)), rng.choice(un, len(un))) for _ in range(B)]
        ne, c = per_sample(z0["pre_logits"], lab)
        point[(d, "PRE", 0)] = metrics(ne, c, z0["pre_mask"], kn, un)
        sources = [(a, z0, a) for a in ARMS] + [(f"RANDOM_K#{i}", runs[(d, t)][1], "RANDOM_K") for i, t in enumerate(RANDOM_TAGS)]
        for name, z, key in sources:
            for k in (10, 20):
                ne, c = per_sample(z[f"{key}_{k}_logits"], lab)
                mk = z[f"{key}_{k}_mask"]
                point[(d, name, k)] = metrics(ne, c, mk, kn, un)
                if k == PRIMARY:
                    reps = [metrics(ne, c, mk, a, u) for a, u in draws]
                    boot[(d, name)] = {m: np.array([x[m] for x in reps]) for m in METRICS}
        for k in (10, 20):
            point[(d, "RANDOM_K", k)] = {m: float(np.mean([point[(d, f"RANDOM_K#{i}", k)][m] for i in range(3)])) for m in METRICS}
        boot[(d, "RANDOM_K")] = {m: np.mean([boot[(d, f"RANDOM_K#{i}")][m] for i in range(3)], axis=0) for m in METRICS}
        # matched update budget: every arm admits exactly the native K_t at each of the 20 window steps
        for tag in RANDOM_TAGS:
            for r in runs[(d, tag)][2]:
                assert int(r["admitted"]) == int(r["native_k"]), (d, tag, r["arm"], r["batch"])
            budget[(d, tag)] = sorted({r["arm"] for r in runs[(d, tag)][2]})
    doms = [d for d in DOMAINS if (d, "NATIVE") in boot]
    rows = []
    for a, b in CONTRASTS:
        for m in METRICS:
            for scope in doms + (["macro"] if doms else []):
                ds = doms if scope == "macro" else [scope]
                dist = np.mean([boot[(d, a)][m] - boot[(d, b)][m] for d in ds], axis=0)
                est = float(np.mean([point[(d, a, PRIMARY)][m] - point[(d, b, PRIMARY)][m] for d in ds]))
                lo, hi = np.percentile(dist, [2.5, 97.5])
                rows.append({"comparison": f"{a}-{b}", "metric": m, "scope": scope, "estimate": est, "ci95_lo": float(lo), "ci95_hi": float(hi)})
    with (OUT / "E0028_PAIRED_BOOTSTRAP.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["comparison", "metric", "scope", "estimate", "ci95_lo", "ci95_hi"])
        w.writeheader()
        w.writerows(rows)
    with (OUT / "E0028_ALL_RUNS.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["domain", "arm", "after_steps", *METRICS])
        w.writeheader()
        for (d, r, k), v in sorted(point.items()):
            w.writerow({"domain": d, "arm": r, "after_steps": k, **{m: float(v[m]) for m in METRICS}})
    est = {(r["comparison"], r["metric"], r["scope"]): r for r in rows}
    g = lambda a, b, m="h", s="macro": est[(f"{a}-{b}", m, s)]  # noqa: E731
    if complete:
        c1 = g("GEO_K", "NATIVE")["estimate"] >= 0.005 and g("GEO_K", "NATIVE")["ci95_lo"] > 0
        c2 = g("GEO_K", "CONF_K")["estimate"] > 0 and g("GEO_K", "RANDOM_K")["estimate"] > 0
        c3 = g("GEO_K", "NATIVE", "fa_u")["estimate"] <= 0.02
        c4 = True
        verdict = "VALIDATED" if (c1 and c2 and c3 and c4) else "NOT VALIDATED"
    else:
        c1 = c2 = c3 = c4 = None
        verdict = "BLOCKED/INCONCLUSIVE (not all registered runs executed with parity)"
    per_domain = {d: {"dH_GEO_minus_NATIVE_pp": 100 * g("GEO_K", "NATIVE", "h", d)["estimate"],
                      "ci95_pp": [100 * g("GEO_K", "NATIVE", "h", d)["ci95_lo"], 100 * g("GEO_K", "NATIVE", "h", d)["ci95_hi"]],
                      "direction": "positive" if g("GEO_K", "NATIVE", "h", d)["estimate"] > 0 else "non-positive"} for d in doms}
    decision = {"experiment": "E0028", "criteria": "VAL_PROTOCOL_GEO_K.md (frozen)", "run_status": {f"{d}|{t}": s for (d, t), s in status.items()},
                "all_runs_executed_with_parity": complete, "matched_budget_verified": {f"{d}|{t}": v for (d, t), v in budget.items()},
                "C1_gain_ge_0.5pp_ci_gt_0": c1, "C2_beats_CONF_and_RANDOMmean": c2, "C3_fa_u_le_2pp": c3, "C4_all_domains_reported": c4,
                "verdict": verdict, "per_domain_GEO_vs_NATIVE": per_domain,
                "macro_pp": {f"{a}-{b}": {m: [100 * g(a, b, m)["estimate"], 100 * g(a, b, m)["ci95_lo"], 100 * g(a, b, m)["ci95_hi"]] for m in METRICS}
                             for a, b in CONTRASTS} if doms else {},
                "random_k_runs_macro_h_vs_native_pp": {f"RANDOM_K#{i}": 100 * float(np.mean([point[(d, f'RANDOM_K#{i}', PRIMARY)]['h'] - point[(d, 'NATIVE', PRIMARY)]['h'] for d in doms])) for i in range(3)} if doms else {},
                "dependence": "CIs resample probe images only (paired across arms). They do not cover stream-order, P1-seed or trajectory "
                              "variability: one P1 seed (1), one stream order, arms share the pre-window state and the probe. Within each domain "
                              "the 20 window steps are sequentially dependent; domains are not independent replicates of the method. "
                              "RANDOM_K spread over 3 offsets is the only selection-noise estimate."}
    (OUT / "E0028_DECISION.json").write_text(json.dumps(decision, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in decision.items() if k not in ("macro_pp", "matched_budget_verified")}, indent=1))
    for k2, v in decision["macro_pp"].items():
        print(f"{k2:<18}" + "  ".join(f"{m} {v[m][0]:+.2f} [{v[m][1]:+.2f},{v[m][2]:+.2f}]" for m in METRICS))
    if "--tracker" in sys.argv:
        record_tracker(point, est, runs, doms, decision)


def record_tracker(point, est, runs, doms, decision):
    ev = []
    for (d, r, k), v in point.items():
        if r == "PRE" or "#" in r:
            continue
        nat, pre = point[(d, "NATIVE", k)], point[(d, "PRE", 0)]
        c = est.get((f"{r}-NATIVE", "h", d)) if k == PRIMARY and r != "NATIVE" else None
        steps = [x for (dd, t), run in runs.items() if dd == d for x in run[2] if x["arm"] == r and (r == "RANDOM_K" or t == "val")]
        adm = sum(int(x["admitted"]) for x in steps)
        st = runs[(d, "val")][0]
        ev.append({"kind": "metric", "id": f"E0028|{d}|{r}|{k}", "data": {
            "experiment": "E0028", "arm": r + (" (mean of 3 rng offsets)" if r == "RANDOM_K" else ""),
            "role": {"NATIVE": "baseline", "GEO_K": "candidate"}.get(r, "control"), "domain": d, "ood_stream": "places365", "seed": "1",
            "checkpoint": f"after {k} of 20 window steps", "primary": k == PRIMARY, "acc_pre": float(pre["acc"]), "acc_post": float(v["acc"]),
            "auroc_pre": float(pre["auroc"]), "auroc_post": float(v["auroc"]), "h_pre": float(pre["h"]), "h_post": float(v["h"]),
            "dh_post_minus_pre": float(v["h"] - pre["h"]), "dh_vs_native": float(v["h"] - nat["h"]),
            "dh_ci_lo": c["ci95_lo"] if c else None, "dh_ci_hi": c["ci95_hi"] if c else None, "fa_u": float(v["fa_u"]), "fr_s": float(v["fr_s"]),
            "unknown_contamination": sum(int(x["admitted_unknown"]) for x in steps) / adm, "admitted": adm,
            "update_norm": float(np.mean([float(x["live_step_norm"]) for x in steps])),
            "runtime_s": st.get(f"{r}_runtime_s"), "vram_mib": st.get(f"{r}_cuda_peak_mib"),
            "uncertainty": "paired stratified probe bootstrap B=10000" if k == PRIMARY else "descriptive checkpoint",
            "definition": AUROC_DEF + "; probe 1024; VAL (independent, pre-registered)",
            "provenance": "VERIFIED_ARTIFACT:e0028_compat/results/E0028_ALL_RUNS.csv", "validation": "PASS"}})
    for a, b in [("GEO_K", "NATIVE"), ("RANDOM_K", "NATIVE"), ("CONF_K", "NATIVE"), ("GH_K", "NATIVE")]:
        c = est[(f"{a}-{b}", "h", "macro")]
        ev.append({"kind": "metric", "id": f"E0028|macro|{a}|20", "data": {
            "experiment": "E0028", "arm": a, "role": "candidate" if a == "GEO_K" else "control", "domain": "macro (gaussian, motion, zoom, frost)",
            "ood_stream": "places365", "seed": "1", "checkpoint": "after 20 window steps", "primary": True, "dh_vs_native": c["estimate"],
            "dh_ci_lo": c["ci95_lo"], "dh_ci_hi": c["ci95_hi"], "uncertainty": "paired stratified probe bootstrap B=10000",
            "definition": AUROC_DEF + "; VAL", "provenance": "VERIFIED_ARTIFACT:e0028_compat/results/E0028_PAIRED_BOOTSTRAP.csv", "validation": "PASS"}})
    print("appended", T.append_events(ev))


if __name__ == "__main__":
    main()
