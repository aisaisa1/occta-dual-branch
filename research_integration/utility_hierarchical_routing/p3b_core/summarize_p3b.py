"""E0021 summary: paired stratified bootstrap, frozen DEV criteria (PROTOCOL.md), tracker update."""
import csv
import json
from pathlib import Path

import numpy as np

from research_integration.oracle_ub.summarize_ub import metrics, per_sample
from research_integration.utility_hierarchical_routing import update_tracker as T
from research_integration.utility_hierarchical_routing.backfill import AUROC_DEF
from research_integration.utility_hierarchical_routing.p3b_core.run_p3b import RULES

HERE = Path(__file__).resolve().parent
DOMAINS = ("shot_noise", "defocus_blur", "glass_blur")
PRIMARY, B, SEED = 20, 10_000, 20261115
METRICS = ("h", "acc", "auroc", "fa_u", "fr_s")
ROLES = {"NATIVE": "baseline", "GH_K": "candidate", "GHU_K": "candidate"}
CONTRASTS = [(r, "NATIVE") for r in RULES[1:]] + [("GH_K", "GEO_K"), ("GH_K", "HIER_K"), ("GH_K", "GFLAT_K"), ("GH_K", "GSHUF_K"),
                                                  ("GHU_K", "GH_K"), ("GU_K", "GEO_K"), ("GHU_K", "GU_K"), ("GH_K", "RANDOM_K"),
                                                  ("GH_K", "CONF_K"), ("GHU_K", "RANDOM_K"), ("GHU_K", "CONF_K"), ("GHU_K", "GEO_K"), ("GHU_K", "HIER_K")]


def main(tag="dev"):
    rng = np.random.default_rng(SEED)
    point, boot, states, steps = {}, {}, {}, {}
    for d in DOMAINS:
        st = json.loads((HERE / tag / d / "run_state.json").read_text(encoding="utf-8"))
        assert st["status"] == "EXECUTED" and st["native_window_bitwise_p1"], d
        states[d] = st
        steps[d] = list(csv.DictReader(open(HERE / tag / d / "steps.csv", encoding="utf-8")))
        z = np.load(HERE / tag / d / "probe_outputs.npz")
        lab = z["labels"]
        kn, un = np.flatnonzero(lab >= 0), np.flatnonzero(lab < 0)
        draws = [(rng.choice(kn, len(kn)), rng.choice(un, len(un))) for _ in range(B)]
        ne, c = per_sample(z["pre_logits"], lab)
        point[(d, "PRE", 0)] = metrics(ne, c, z["pre_mask"], kn, un)
        for r in RULES:
            for k in (10, 20):
                ne, c = per_sample(z[f"{r}_{k}_logits"], lab)
                mk = z[f"{r}_{k}_mask"]
                point[(d, r, k)] = metrics(ne, c, mk, kn, un)
                if k == PRIMARY:
                    reps = [metrics(ne, c, mk, a, u) for a, u in draws]
                    boot[(d, r)] = {m: np.array([x[m] for x in reps]) for m in METRICS}
    rows = []
    for a, b in CONTRASTS:
        for m in METRICS:
            for scope in DOMAINS + ("macro",):
                ds = DOMAINS if scope == "macro" else (scope,)
                dist = np.mean([boot[(d, a)][m] - boot[(d, b)][m] for d in ds], axis=0)
                est = float(np.mean([point[(d, a, PRIMARY)][m] - point[(d, b, PRIMARY)][m] for d in ds]))
                lo, hi = np.percentile(dist, [2.5, 97.5])
                rows.append({"comparison": f"{a}-{b}", "metric": m, "scope": scope, "estimate": est, "ci95_lo": float(lo), "ci95_hi": float(hi)})
    with (HERE / "P3B_PAIRED_BOOTSTRAP.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with (HERE / "P3B_ALL_RUNS.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["domain", "arm", "after_steps", *METRICS])
        w.writeheader()
        for (d, r, k), v in sorted(point.items()):
            w.writerow({"domain": d, "arm": r, "after_steps": k, **{m: float(v[m]) for m in METRICS}})
    est = {(r["comparison"], r["metric"], r["scope"]): r for r in rows}
    g = lambda a, b, m="h": est[(f"{a}-{b}", m, "macro")]  # noqa: E731
    verdicts = {}
    for cand in ("GH_K", "GHU_K"):
        c1 = g(cand, "NATIVE")["estimate"] >= 0.005 and g(cand, "NATIVE")["ci95_lo"] > 0
        c2 = all(g(cand, ctl)["estimate"] > 0 for ctl in ("RANDOM_K", "CONF_K", "GEO_K", "HIER_K"))
        c3 = g(cand, "NATIVE", "fa_u")["estimate"] <= 0.02
        verdicts[cand] = {"c1_gain_vs_native": c1, "c2_beats_controls": c2, "c3_fa_u": c3, "dev_positive": c1 and c2 and c3}
    hierarchy_supported = g("GH_K", "GFLAT_K")["estimate"] > 0 and g("GH_K", "GSHUF_K")["estimate"] > 0
    utility_supported = g("GHU_K", "GH_K")["estimate"] > 0 and g("GU_K", "GEO_K")["estimate"] > 0
    any_pos = any(v["dev_positive"] for v in verdicts.values())
    decision = {"criteria": "PROTOCOL.md (frozen)", "verdicts": verdicts, "hierarchy_component_supported": hierarchy_supported,
                "utility_proxy_supported": utility_supported, "decision": "DEV_POSITIVE -> VAL" if any_pos else "REVISE",
                "key_contrasts_macro_h": {f"{a}-{b}": [g(a, b)["estimate"], g(a, b)["ci95_lo"], g(a, b)["ci95_hi"]] for a, b in CONTRASTS}}
    (HERE / "P3B_DECISION.json").write_text(json.dumps(decision, indent=2), encoding="utf-8")
    ev = []
    for (d, r, k), v in point.items():
        if r == "PRE":
            continue
        nat, pre = point[(d, "NATIVE", k)], point[(d, "PRE", 0)]
        c = est.get((f"{r}-NATIVE", "h", d)) if k == PRIMARY else None
        s = [x for x in steps[d] if x["arm"] == r]
        adm = sum(int(x["admitted"]) for x in s)
        ev.append({"kind": "metric", "id": f"E0021|{d}|{r}|{k}", "data": {
            "experiment": "E0021", "arm": r, "role": ROLES.get(r, "control"), "domain": d, "ood_stream": "places365", "seed": "1",
            "checkpoint": f"after {k} of 20 window steps", "primary": k == PRIMARY, "acc_pre": float(pre["acc"]), "acc_post": float(v["acc"]),
            "auroc_pre": float(pre["auroc"]), "auroc_post": float(v["auroc"]), "h_pre": float(pre["h"]), "h_post": float(v["h"]),
            "dh_post_minus_pre": float(v["h"] - pre["h"]), "dh_vs_native": float(v["h"] - nat["h"]),
            "dh_ci_lo": c["ci95_lo"] if c else None, "dh_ci_hi": c["ci95_hi"] if c else None, "fa_u": float(v["fa_u"]), "fr_s": float(v["fr_s"]),
            "unknown_contamination": sum(int(x["admitted_unknown"]) for x in s) / adm, "admitted": adm,
            "update_norm": float(np.mean([float(x["live_step_norm"]) for x in s])), "runtime_s": states[d].get(f"{r}_runtime_s"),
            "vram_mib": states[d].get(f"{r}_cuda_peak_mib"),
            "uncertainty": "paired stratified probe bootstrap B=10000" if k == PRIMARY else "descriptive checkpoint",
            "definition": AUROC_DEF + "; probe 1024; DEV exploratory", "provenance": "VERIFIED_ARTIFACT:p3b_core/P3B_ALL_RUNS.csv", "validation": "PASS"}})
    for r in RULES[1:]:
        c = g(r, "NATIVE")
        ev.append({"kind": "metric", "id": f"E0021|macro|{r}|20", "data": {
            "experiment": "E0021", "arm": r, "role": ROLES.get(r, "control"), "domain": "macro (shot, defocus, glass)", "ood_stream": "places365",
            "seed": "1", "checkpoint": "after 20 window steps", "primary": True, "dh_vs_native": c["estimate"], "dh_ci_lo": c["ci95_lo"],
            "dh_ci_hi": c["ci95_hi"], "uncertainty": "paired stratified probe bootstrap B=10000", "definition": AUROC_DEF + "; DEV exploratory",
            "provenance": "VERIFIED_ARTIFACT:p3b_core/P3B_PAIRED_BOOTSTRAP.csv", "validation": "PASS"}})
    summary = "; ".join(f"{a}-{b} {100 * g(a, b)['estimate']:+.2f} pp [{100 * g(a, b)['ci95_lo']:+.2f},{100 * g(a, b)['ci95_hi']:+.2f}]"
                        for a, b in [("GH_K", "NATIVE"), ("GHU_K", "NATIVE"), ("GH_K", "GEO_K"), ("GH_K", "GFLAT_K"), ("GH_K", "GSHUF_K"), ("GHU_K", "GH_K")])
    rec = T.load_registry()[("experiment", "E0021")]
    rec.update(result="GO" if any_pos else "REVISE", status="COMPLETED", outcome_class="POSITIVE_EXPLORATORY" if any_pos else "NEGATIVE",
               reason=f"DEV macro H at 20 steps: {summary}; hierarchy supported={hierarchy_supported}; utility proxy supported={utility_supported}",
               next_action="VAL run of frozen candidate" if any_pos else "post-hoc mechanism audit E0023/E0024; FAILURE_ANALYSIS",
               provenance="VERIFIED_ARTIFACT:p3b_core/P3B_DECISION.json")
    ev.append({"kind": "experiment", "id": "E0021", "data": rec})
    print("appended", T.append_events(ev))
    print(T.build())
    print(json.dumps({k: v for k, v in decision.items() if k != "key_contrasts_macro_h"}, indent=2))
    for k2, v in decision["key_contrasts_macro_h"].items():
        print(f"{k2:<22} {100 * v[0]:+.2f} pp [{100 * v[1]:+.2f}, {100 * v[2]:+.2f}]")


if __name__ == "__main__":
    main()
