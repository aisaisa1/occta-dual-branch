"""E0023/E0024 post-hoc mechanism analysis (EXPLORATORY; no rule or threshold of E0021 is changed).

Writes into ./results/:
  A_eligibility_fallback.csv   per arm x domain x batch: eligible, selected, fallback, fallback %
  B_overlap.csv                set overlap / symmetric difference for the requested rule pairs
                               (actual trajectories, and counterfactual at identical NATIVE states)
  C_recovery.csv               known wrong-leaf admitted, native-rejected knowns recovered, new unknowns
  D_eligibility_strata.csv     HIER / FLAT / SHUF eligibility by sample group and support quintile, and
                               composition at matched eligibility counts (top-n by support)
  E_diversity_utility.csv      one-step utility vs diversity (within-batch Spearman, fixed-effect OLS),
                               and paired one-step utility contrasts (bootstrap over batches)
"""
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from research_integration.utility_hierarchical_routing import update_tracker as T

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
DOMAINS = ("shot_noise", "defocus_blur", "glass_blur")
RULES = ("NATIVE", "RANDOM_K", "CONF_K", "GEO_K", "HIER_K", "GH_K", "GFLAT_K", "GSHUF_K", "GHU_K", "GU_K")
GATE = {"HIER_K": "hier", "GH_K": "GH", "GHU_K": "GH", "GFLAT_K": "GFLAT", "GSHUF_K": "GSHUF", "GU_K": "geo"}
PAIRS = (("GH_K", "GEO_K"), ("GHU_K", "GU_K"), ("GH_K", "GFLAT_K"), ("GH_K", "GSHUF_K"), ("GHU_K", "GH_K"))


def write(name, rows):
    RES.mkdir(exist_ok=True)
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with (RES / name).open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def main():
    A, Bo, C, D = [], [], [], []
    fidelity = {}
    for d in DOMAINS:
        fid = json.loads((HERE / "replay" / d / "fidelity.json").read_text(encoding="utf-8"))
        fidelity[d] = fid["all_bitwise_equal_to_E0021"]
        assert fidelity[d], f"replay of {d} not bitwise equal; refusing to analyse"
        z = np.load(HERE / "replay" / d / "audit_arrays.npz")
        y, nat = z["labels"], z["native_p1"].astype(bool)
        known = y >= 0
        for r in RULES:
            m = z[f"{r}__mask"].astype(bool)
            pred = z[f"{r}__pred"]
            wrong = known & (pred != np.where(known, y, -1))
            for t in range(m.shape[0]):
                kt = int(m[t].sum())
                if r in GATE:
                    e = int(z[f"{r}__elig_{GATE[r]}"][t].sum())
                    fb = max(0, kt - e)
                else:
                    e, fb = None, 0
                A.append({"domain": d, "arm": r, "batch_idx": t, "eligible": e, "selected": kt, "fallback": fb,
                          "fallback_pct": 100.0 * fb / kt})
            C.append({"domain": d, "arm": r, "admitted": int(m.sum()), "admitted_unknown": int((m & ~known).sum()),
                      "admitted_known": int((m & known).sum()), "known_wrong_leaf_admitted": int((m & wrong).sum()),
                      "known_correct_leaf_admitted": int((m & known & ~wrong).sum()),
                      "native_rejected_known_recovered": int((m & known & ~nat).sum()),
                      "native_admitted_known_dropped": int((~m & known & nat).sum()),
                      "new_unknown_admitted": int((m & ~known & ~nat).sum()),
                      "native_unknown_kept": int((m & ~known & nat).sum()),
                      "wrong_leaf_among_recovered": int((m & wrong & ~nat).sum())})
        # actual-trajectory overlaps (different states) and counterfactual overlaps at identical NATIVE states
        for a, b in PAIRS:
            ma, mb = z[f"{a}__mask"].astype(bool), z[f"{b}__mask"].astype(bool)
            ca, cb = z[f"NATIVE__cf_{a}"].astype(bool), z[f"NATIVE__cf_{b}"].astype(bool)
            k = ma.sum(1)
            Bo.append({"domain": d, "pair": f"{a} vs {b}", "mean_k": float(k.mean()),
                       "actual_mean_overlap": float((ma & mb).sum(1).mean()), "actual_mean_symdiff": float((ma ^ mb).sum(1).mean()),
                       "actual_jaccard": float(((ma & mb).sum(1) / np.maximum((ma | mb).sum(1), 1)).mean()),
                       "cf_native_state_mean_overlap": float((ca & cb).sum(1).mean()), "cf_native_state_mean_symdiff": float((ca ^ cb).sum(1).mean()),
                       "cf_native_state_jaccard": float(((ca & cb).sum(1) / np.maximum((ca | cb).sum(1), 1)).mean()),
                       "cf_symdiff_unknown_in_a_only": int((ca & ~cb & ~known).sum()), "cf_symdiff_unknown_in_b_only": int((cb & ~ca & ~known).sum()),
                       "cf_symdiff_wrongleaf_in_a_only": int((ca & ~cb & known & (z["NATIVE__pred"] != np.where(known, y, -1))).sum()),
                       "cf_symdiff_wrongleaf_in_b_only": int((cb & ~ca & known & (z["NATIVE__pred"] != np.where(known, y, -1))).sum())})
        # eligibility at identical NATIVE states, by group and support quintile
        sup, pred = z["NATIVE__support"], z["NATIVE__pred"]
        wrong = known & (pred != np.where(known, y, -1))
        groups = {"known_correct": known & ~wrong, "known_wrong_leaf": wrong, "unknown": ~known}
        q = np.quantile(sup, [0.2, 0.4, 0.6, 0.8])
        quint = np.searchsorted(q, sup)
        for meth in ("hier", "flat", "shuf", "geo", "GH", "GFLAT", "GSHUF"):
            el = z[f"NATIVE__elig_{meth}"].astype(bool)
            for gname, gm in groups.items():
                D.append({"domain": d, "analysis": "eligibility_rate", "method": meth, "group": gname, "stratum": "all",
                          "n": int(gm.sum()), "rate": float(el[gm].mean())})
                for s in range(5):
                    mm = gm & (quint == s)
                    if mm.any():
                        D.append({"domain": d, "analysis": "eligibility_rate", "method": meth, "group": gname, "stratum": f"support_q{s + 1}",
                                  "n": int(mm.sum()), "rate": float(el[mm].mean())})
        # matched eligibility count: per batch n = min(|E_GH|,|E_GFLAT|,|E_GSHUF|); top-n by support from each
        comp = {m: {"unknown": 0, "wrong": 0, "n": 0} for m in ("GH", "GFLAT", "GSHUF")}
        for t in range(sup.shape[0]):
            els = {m: z[f"NATIVE__elig_{m}"][t].astype(bool) for m in comp}
            n = min(int(e.sum()) for e in els.values())
            for m, e in els.items():
                idx = np.flatnonzero(e)
                top = idx[np.argsort(-sup[t][idx], kind="stable")[:n]]
                comp[m]["unknown"] += int((~known[t][top]).sum())
                comp[m]["wrong"] += int(wrong[t][top].sum())
                comp[m]["n"] += n
        for m, v in comp.items():
            D.append({"domain": d, "analysis": "matched_eligibility_topn_by_support", "method": m, "group": "selected", "stratum": "all",
                      "n": v["n"], "unknown_rate": v["unknown"] / max(v["n"], 1), "wrong_leaf_rate": v["wrong"] / max(v["n"], 1)})
    write("A_eligibility_fallback.csv", A)
    write("B_overlap.csv", Bo)
    write("C_recovery.csv", C)
    write("D_eligibility_strata.csv", D)
    # ---- E: diversity vs one-step utility (only once E0024 has finished for all domains)
    if not all((HERE / "utility_probe" / d / "utility_rows.csv").exists() and (HERE / "utility_probe" / d / f"state_b{38 if d != 'glass_blur' else 18}.npz").exists() for d in DOMAINS):
        print(json.dumps({"replay_fidelity": fidelity, "E": "skipped: E0024 incomplete"}, indent=1))
        return A, Bo, C, D, None
    rows = []
    for d in DOMAINS:
        p = HERE / "utility_probe" / d / "utility_rows.csv"
        rows += [dict(r) for r in csv.DictReader(open(p, encoding="utf-8"))]
    for r in rows:
        for k in ("d_h_score_entropy", "distinct_groups3", "group_entropy", "mean_support", "mean_msp", "unknown", "known_wrong_leaf"):
            r[k] = float(r[k])
    E = []
    keyb = sorted({(r["domain"], r["batch"]) for r in rows})
    for subset, filt in (("all_sets", lambda r: True), ("random_sets_only", lambda r: r["set"].startswith("RANDOM"))):
        for feat in ("distinct_groups3", "group_entropy", "mean_support", "unknown", "known_wrong_leaf"):
            rhos = []
            for kb in keyb:
                grp = [r for r in rows if (r["domain"], r["batch"]) == kb and filt(r)]
                x, v = [g[feat] for g in grp], [g["d_h_score_entropy"] for g in grp]
                if len(set(x)) > 1 and len(set(v)) > 1:
                    rhos.append(spearmanr(x, v).correlation)
            rhos = np.asarray(rhos)
            bs = np.random.default_rng(0).choice(rhos, (10000, len(rhos))).mean(1) if len(rhos) else np.array([np.nan])
            E.append({"analysis": "within_batch_spearman", "subset": subset, "feature": feat, "n_batches": len(rhos),
                      "mean_rho": float(rhos.mean()) if len(rhos) else None, "ci95_lo": float(np.percentile(bs, 2.5)), "ci95_hi": float(np.percentile(bs, 97.5))})
    # fixed-effect OLS on all sets: V ~ diversity + support + msp + unknown (batch-demeaned)
    X = np.array([[r["group_entropy"], r["mean_support"], r["mean_msp"], r["unknown"]] for r in rows])
    v = np.array([r["d_h_score_entropy"] for r in rows])
    ids = np.array([f"{r['domain']}|{r['batch']}" for r in rows])
    Xd, vd = X.copy(), v.copy()
    for g in np.unique(ids):
        m = ids == g
        Xd[m] -= Xd[m].mean(0)
        vd[m] -= vd[m].mean()
    Xs = (Xd - 0) / np.maximum(Xd.std(0), 1e-12)
    beta = np.linalg.lstsq(Xs, vd, rcond=None)[0]
    boots = []
    rg = np.random.default_rng(1)
    groups = np.unique(ids)
    for _ in range(2000):
        pick = rg.choice(groups, len(groups))
        mm = np.concatenate([np.flatnonzero(ids == g) for g in pick])
        boots.append(np.linalg.lstsq(Xs[mm], vd[mm], rcond=None)[0])
    boots = np.asarray(boots)
    for i, name in enumerate(("group_entropy", "mean_support", "mean_msp", "unknown")):
        E.append({"analysis": "fixed_effect_ols_std_beta (pp H per SD)", "subset": "all_sets", "feature": name, "n_batches": len(groups),
                  "mean_rho": 100 * float(beta[i]), "ci95_lo": 100 * float(np.percentile(boots[:, i], 2.5)), "ci95_hi": 100 * float(np.percentile(boots[:, i], 97.5))})
    # paired one-step utility contrasts at identical states
    for a, b in (("GHU_K", "GH_K"), ("GU_K", "GEO_K"), ("GH_K", "GEO_K"), ("GH_K", "GFLAT_K"), ("GH_K", "GSHUF_K"), ("GH_K", "NATIVE"), ("GEO_K", "NATIVE")):
        diffs = []
        for kb in keyb:
            va = [r["d_h_score_entropy"] for r in rows if (r["domain"], r["batch"]) == kb and r["set"] == a]
            vb = [r["d_h_score_entropy"] for r in rows if (r["domain"], r["batch"]) == kb and r["set"] == b]
            if va and vb:
                diffs.append(va[0] - vb[0])
        diffs = np.asarray(diffs)
        bs = np.random.default_rng(2).choice(diffs, (10000, len(diffs))).mean(1)
        E.append({"analysis": "paired_one_step_utility (pp H)", "subset": f"{a} - {b}", "feature": "dH one step", "n_batches": len(diffs),
                  "mean_rho": 100 * float(diffs.mean()), "ci95_lo": 100 * float(np.percentile(bs, 2.5)), "ci95_hi": 100 * float(np.percentile(bs, 97.5))})
    write("E_diversity_utility.csv", E)
    print(json.dumps({"replay_fidelity": fidelity}, indent=1))
    return A, Bo, C, D, E


if __name__ == "__main__":
    main()
