"""PART 20 X15 (CPU): post-hoc score controls on the same F (PO_LR) logits, DINOv2 off, seeds 1-3, IN-C and LAION-C int 3.
Arms (PREREG C.8): S-E energy | S-MSP | S-ML max logit | S-ET energy with global T (chosen on IN-C Places365 seed 1, grid,
max mean AUROC over 15 domains, tie -> closest to 1) | S-RZ RunningZ(energy) | S-BC batch-EMA centring of the reconstructed
feature (no source stats, no scale) | S-K2 default K2. ACC from F for all but S-BC and S-K2.
Rule X15-R1: d = AUROC(S-K2) - max(S-ET, S-RZ, S-BC) per unit, CI lower > 0 (IN-C 5 streams, LAION 6), Holm (family in
part20_summary).
  python -B -m research_integration.port_5080.pace_final.part20_x15 [--jobs 8]
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.special import logsumexp, softmax

from research_integration.port_5080.pace_final import part20_k2x as X

OUT = X.MIR / "29_posthoc_controls"
GRID = (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0)
ARMS = ("S-E", "S-MSP", "S-ML", "S-ET", "S-RZ", "S-BC", "S-K2")


def choose_T():
    """dev stream: IN-C Places365 seed 1, energy T*lse(L/T) of F, mean AUROC over 15 domains."""
    au = {T: [] for T in GRID}
    for k in X.keys("imagenet_c"):
        d = X.load("imagenet_c", "places365", 1, k, ("L1",))
        L = d["L1"].astype(np.float64); kn = d["y"] >= 0
        for T in GRID:
            au[T].append(100 * X.roc_auc_score(kn, T * logsumexp(L / T, axis=1)))
    m = {T: float(np.mean(v)) for T, v in au.items()}
    best = max(m.values())
    T = min([t for t, v in m.items() if v == best], key=lambda t: abs(t - 1))
    return T, m


def worker(job):
    bn, st, sd, T = job
    rz = X.RunningZ(); kbc = X.K2X(mode="center"); kk2 = X.K2X()
    rows = []
    for di, k in enumerate(X.keys(bn)):
        d = X.load(bn, st, sd, k, ("L1",))
        y = d["y"]; L = d["L1"].astype(np.float64); f = X.feat(d["L1"])
        lpF = X.logsm(d["L1"])
        Lbc = X.to_logit(kbc(f)); Lk2 = X.to_logit(kk2(f))
        e = X.lse(d["L1"])
        spec = {"S-E": (lpF, e), "S-MSP": (lpF, softmax(L, axis=1).max(1)), "S-ML": (lpF, L.max(1)),
                "S-ET": (lpF, T * logsumexp(L / T, axis=1)), "S-RZ": (lpF, rz(e)),
                "S-BC": (X.logsm(Lbc), X.lse(Lbc)), "S-K2": (X.logsm(Lk2), X.lse(Lk2))}
        for a, (c, s) in spec.items():
            rows.append({"benchmark": bn, "stream": st, "group": X.group(st), "seed": sd, "domain_index": di, "domain": k[3:],
                         "arm": a, **X.met(c, s, y)})
    return rows


def units(rows, bn, arm, m, streams):
    U = {}
    for r in rows:
        if r["benchmark"] == bn and r["arm"] == arm and r["stream"] in streams:
            U.setdefault((r["stream"], r["seed"]), []).append(r[m])
    return {k: float(np.mean(v)) for k, v in U.items()}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    T, mT = choose_T()
    (OUT / "X15_T_selection.json").write_text(json.dumps({"T": T, "mean_auroc_dev": mT, "dev": "imagenet_c places365 seed 1"}, indent=1))
    jobs = [(bn, st, sd, T) for bn in ("imagenet_c", "laion_c") for st in X.ST for sd in (1, 2, 3)]
    rows = []
    with ProcessPoolExecutor(a.jobs) as ex:
        for rr in ex.map(worker, jobs):
            rows += rr
    X.wcsv(OUT / "X15_per_domain.csv", rows)
    summ, rules = [], {}
    for bn in ("imagenet_c", "laion_c"):
        for grp, sts in (("all", X.CONF[bn]), ("near", [s for s in X.CONF[bn] if s in X.NEAR]), ("far", [s for s in X.CONF[bn] if s in X.FAR]),
                         ("places365_dev", ["places365"])):
            for arm in ARMS:
                rec = {"benchmark": bn, "group": grp, "arm": arm}
                for m in ("acc", "auroc", "h"):
                    u = units(rows, bn, arm, m, sts); rec[m] = float(np.mean(list(u.values())))
                if arm != "S-K2":
                    for m in ("acc", "auroc", "h"):
                        uk, ua = units(rows, bn, "S-K2", m, sts), units(rows, bn, arm, m, sts)
                        cl = {}
                        for (s, sd), v in uk.items():
                            cl.setdefault(s, []).append(v - ua[(s, sd)])
                        b = X.boot(cl) if grp != "places365_dev" else {"mean": float(np.mean(sum(cl.values(), []))), "ci_lo": float("nan"),
                                                                           "ci_hi": float("nan"), "p": float("nan"), "wins": int(sum(x > 0 for x in sum(cl.values(), []))),
                                                                           "n_units": len(uk)}
                        rec.update({f"K2_minus_{m}": b["mean"], f"K2_minus_{m}_lo": b["ci_lo"], f"K2_minus_{m}_hi": b["ci_hi"],
                                    f"K2_minus_{m}_wins": b["wins"], f"K2_minus_{m}_n": b["n_units"]})
                summ.append(rec)
            # rule X15-R1 (all confirmatory streams) and descriptive per group
            uk = units(rows, bn, "S-K2", "auroc", sts)
            uo = {a_: units(rows, bn, a_, "auroc", sts) for a_ in ("S-ET", "S-RZ", "S-BC")}
            cl, best = {}, {}
            for (s, sd), v in uk.items():
                mx = max(uo[a_][(s, sd)] for a_ in uo)
                bo = max(uo, key=lambda q: uo[q][(s, sd)])
                best[bo] = best.get(bo, 0) + 1
                cl.setdefault(s, []).append(v - mx)
            if grp != "places365_dev":
                b = X.boot(cl)
                rules[f"{bn}|{grp}"] = {**b, "best_other_counts": best, "pass_ci": b["ci_lo"] > 0}
    X.wcsv(OUT / "X15_summary.csv", summ)
    res = {"T": T, "rules": rules, "commit": X.git_head()}
    (OUT / "X15_rules.json").write_text(json.dumps(res, indent=1))
    # table
    L = ["# X15: kontrol post-hoc pada logit F (PO_LR), DINOv2 off, seed 1-3", "",
         f"T (S-ET) dipilih di IN-C Places365 seed 1: **T = {T}** (rata-rata AUROC per T: " +
         ", ".join(f"{t}: {v:.2f}" for t, v in mT.items()) + ")", ""]
    for bn in ("imagenet_c", "laion_c"):
        for grp in ("all", "near", "far"):
            L += [f"## {bn} — {grp} ({'5 stream konfirmatori' if bn == 'imagenet_c' and grp == 'all' else grp})", "",
                  "| arm | ACC | AUROC | H | S-K2 − arm ΔAUROC [CI] menang | S-K2 − arm ΔH [CI] menang |", "|---|---|---|---|---|---|"]
            for r in summ:
                if r["benchmark"] == bn and r["group"] == grp:
                    if r["arm"] == "S-K2":
                        L.append(f"| {r['arm']} | {r['acc']:.2f} | {r['auroc']:.2f} | {r['h']:.2f} | – | – |")
                    else:
                        L.append(f"| {r['arm']} | {r['acc']:.2f} | {r['auroc']:.2f} | {r['h']:.2f} | "
                                 f"{r['K2_minus_auroc']:+.2f} [{r['K2_minus_auroc_lo']:+.2f}, {r['K2_minus_auroc_hi']:+.2f}] {r['K2_minus_auroc_wins']}/{r['K2_minus_auroc_n']} | "
                                 f"{r['K2_minus_h']:+.2f} [{r['K2_minus_h_lo']:+.2f}, {r['K2_minus_h_hi']:+.2f}] {r['K2_minus_h_wins']}/{r['K2_minus_h_n']} |")
            q = rules[f"{bn}|{grp}"]
            L += ["", f"S-K2 − max(S-ET, S-RZ, S-BC) ΔAUROC: {X.fmt(q)}, p {q['p']:.4f}, menang {q['wins']}/{q['n_units']}; arm terbaik lain per unit: {q['best_other_counts']}"
                  + ("  ← **X15-R1** (konfirmatori)" if grp == "all" else " (deskriptif)"), ""]
    (OUT / "TABLE_X15.md").write_text("\n".join(L) + "\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
