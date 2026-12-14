"""PART 20 X1 (CPU): reference-composition sweep. System F (PO_LR), DINOv2 off, IN-C + LAION-C int 3, seeds 1-3.
Per batch a reference population of fixed size n (24; sensitivity 16, V-aff only) with k true-known and n-k true-unknown
samples (PREREG C.3: RNG per unit and (n, k), shared by the three variants; shortfall filled from the other group and counted
in fallback_rate). Variants: V-aff (mu, sigma from the population), V-mu (mu from the population, sigma whole batch), V-sd
(sigma from the population, mu whole batch); EMA rho 0.9 each. dAUROC(lambda) = AUROC(variant) - AUROC(F).
  python -B -m research_integration.port_5080.pace_final.part20_x1 [--jobs 8]
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.stats import spearmanr

from research_integration.port_5080.pace_final import part20_k2x as X

OUT = X.MIR / "20_part20"
K24 = (0, 3, 6, 9, 12, 15, 18, 21, 24)
K16 = (0, 2, 4, 6, 8, 10, 12, 14, 16)
VARS = ("V-aff", "V-mu", "V-sd")


def population(rng, knb, n, k):
    """one batch: bool mask with k knowns + (n-k) unknowns; returns mask, filled?"""
    ik, iu = np.flatnonzero(knb), np.flatnonzero(~knb)
    tk, tu = k, n - k
    fill = False
    if len(ik) < tk:
        tu += tk - len(ik); tk = len(ik); fill = True
    if len(iu) < tu:
        tk += tu - len(iu); tu = len(iu); fill = True
    m = np.zeros(len(knb), bool)
    if tk:
        m[rng.choice(ik, tk, replace=False)] = True
    if tu:
        m[rng.choice(iu, tu, replace=False)] = True
    return m, fill


def worker(job):
    bn, st, sd = job
    cfg = [(24, k, v) for k in K24 for v in VARS] + [(16, k, "V-aff") for k in K16]
    K = {c: X.K2X() for c in cfg}
    rngs = {(n, k): X.unit_rng(bn, st, sd, f"n{n}|k{k}") for n, k, _ in cfg}
    rows = []
    for di, k_ in enumerate(X.keys(bn)):
        d = X.load(bn, st, sd, k_, ("L1",))
        y = d["y"]; kn = y >= 0; nb = len(y) // 64; knb = kn.reshape(nb, 64)
        f = X.feat(d["L1"])
        base = X.met(X.logsm(d["L1"]), X.lse(d["L1"]), y)
        pops = {}
        for (n, k), rng in rngs.items():
            ms, fl = zip(*[population(rng, knb[j], n, k) for j in range(nb)])
            pops[(n, k)] = (list(ms), float(np.mean(fl)), float(np.mean([(~kn.reshape(nb, 64)[j][ms[j]]).mean() for j in range(nb)])))
        for (n, k, v) in cfg:
            ms, fr, contam = pops[(n, k)]
            mm = ms if v in ("V-aff", "V-mu") else None
            msd = ms if v in ("V-aff", "V-sd") else None
            Lk = X.to_logit(K[(n, k, v)](f, mm, msd))
            r = X.met(X.logsm(Lk), X.lse(Lk), y)
            rows.append({"benchmark": bn, "stream": st, "group": X.group(st), "seed": sd, "domain_index": di, "domain": k_[3:],
                         "variant": v, "n": n, "k": k, "lambda": k / n, **r, "F_acc": base["acc"], "F_auroc": base["auroc"], "F_h": base["h"],
                         "dacc": r["acc"] - base["acc"], "dauroc": r["auroc"] - base["auroc"], "dh": r["h"] - base["h"],
                         "fallback_rate": fr, "unknown_share": contam})
    return rows


def unit_mean(rows, bn, v, n, k, m, streams):
    U = {}
    for r in rows:
        if r["benchmark"] == bn and r["variant"] == v and r["n"] == n and r["k"] == k and r["stream"] in streams:
            U.setdefault((r["stream"], r["seed"]), []).append(r[m])
    return {kk: float(np.mean(x)) for kk, x in U.items()}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args()
    jobs = [(bn, st, sd) for bn in ("imagenet_c", "laion_c") for st in X.ST for sd in (1, 2, 3)]
    rows = []
    with ProcessPoolExecutor(a.jobs) as ex:
        for rr in ex.map(worker, jobs):
            rows += rr
    X.wcsv(OUT / "X1_lambda_sweep_per_domain.csv", rows)
    # per unit x lambda x variant
    uni = {}
    for r in rows:
        kk = (r["benchmark"], r["stream"], r["group"], r["seed"], r["variant"], r["n"], r["k"], r["lambda"])
        uni.setdefault(kk, []).append(r)
    urows = [{"benchmark": kk[0], "stream": kk[1], "group": kk[2], "seed": kk[3], "variant": kk[4], "n": kk[5], "k": kk[6], "lambda": kk[7],
              **{m: float(np.mean([q[m] for q in v])) for m in ("acc", "auroc", "h", "dacc", "dauroc", "dh", "fallback_rate", "unknown_share")}}
             for kk, v in uni.items()]
    X.wcsv(OUT / "X1_lambda_sweep.csv", urows)
    summ, res = [], {"commit": X.git_head()}
    for bn in ("imagenet_c", "laion_c"):
        conf = X.CONF[bn]
        groups = {"all": conf, "near": [s for s in conf if s in X.NEAR], "far": [s for s in conf if s in X.FAR]}
        if bn == "imagenet_c":
            groups["places365_dev"] = ["places365"]
        for n, KK, vs in ((24, K24, VARS), (16, K16, ("V-aff",))):
            for v in vs:
                for g, sts in groups.items():
                    for k in KK:
                        rec = {"benchmark": bn, "n": n, "variant": v, "group": g, "k": k, "lambda": k / n}
                        for m in ("acc", "auroc", "h", "dacc", "dauroc", "dh", "fallback_rate"):
                            u = unit_mean(rows, bn, v, n, k, m, sts); rec[m] = float(np.mean(list(u.values())))
                            if m in ("dacc", "dauroc", "dh") and g != "places365_dev":
                                cl = {}
                                for (s, sd), x in u.items():
                                    cl.setdefault(s, []).append(x)
                                b = X.boot(cl); rec[f"{m}_lo"], rec[f"{m}_hi"] = b["ci_lo"], b["ci_hi"]
                        summ.append(rec)
        # X1-R1 (V-aff, n 24, all confirmatory streams)
        u0 = unit_mean(rows, bn, "V-aff", 24, 0, "dauroc", conf); u1 = unit_mean(rows, bn, "V-aff", 24, 24, "dauroc", conf)
        cl = {}
        for (s, sd), x in u0.items():
            cl.setdefault(s, []).append(x - u1[(s, sd)])
        b = X.boot(cl)
        curve = [float(np.mean(list(unit_mean(rows, bn, "V-aff", 24, k, "dauroc", conf).values()))) for k in K24]
        rho = float(spearmanr([k / 24 for k in K24], curve).correlation)
        res[f"X1-R1|{bn}"] = {**b, "spearman": rho, "curve_dauroc": curve, "pass_ci": b["ci_lo"] > 0, "pass_spearman": rho <= -0.8}
        # X1-R2 (descriptive-strong): range = dAUROC(l0) - dAUROC(l1) per unit, near vs far
        for v in ("V-mu", "V-sd"):
            rg = {}
            for g in ("near", "far"):
                sts = groups[g]
                a0 = unit_mean(rows, bn, v, 24, 0, "dauroc", sts); a1 = unit_mean(rows, bn, v, 24, 24, "dauroc", sts)
                c = {}
                for (s, sd), x in a0.items():
                    c.setdefault(s, []).append(x - a1[(s, sd)])
                rg[g] = c
            bb = X.boot_strat(rg["far"], rg["near"]) if v == "V-mu" else X.boot_strat(rg["near"], rg["far"])
            res[f"X1-R2|{bn}|{v}"] = {**bb, "contrast": "far - near" if v == "V-mu" else "near - far",
                                     "range_near": float(np.mean(sum(rg["near"].values(), []))), "range_far": float(np.mean(sum(rg["far"].values(), [])))}
    X.wcsv(OUT / "X1_summary.csv", summ)
    (OUT / "X1_rules.json").write_text(json.dumps(res, indent=1))
    figure(summ)
    print(json.dumps(res, indent=1))


def figure(summ):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 2, figsize=(9, 6.4), sharex=True)
    col = {"V-aff": "#1f77b4", "V-mu": "#d62728", "V-sd": "#2ca02c"}
    for i, bn in enumerate(("imagenet_c", "laion_c")):
        for j, g in enumerate(("near", "far")):
            a_ = ax[i, j]
            for v in VARS:
                s = sorted([r for r in summ if r["benchmark"] == bn and r["group"] == g and r["variant"] == v and r["n"] == 24], key=lambda r: r["k"])
                x = [r["lambda"] for r in s]; yv = [r["dauroc"] for r in s]
                a_.plot(x, yv, "-o", ms=3, color=col[v], label=v)
                a_.fill_between(x, [r["dauroc_lo"] for r in s], [r["dauroc_hi"] for r in s], color=col[v], alpha=0.12, lw=0)
            a_.axhline(0, color="k", lw=0.6)
            a_.set_title(f"{'ImageNet-C' if bn == 'imagenet_c' else 'LAION-C'} — {g}-OOD", fontsize=10)
            if j == 0:
                a_.set_ylabel("ΔAUROC vs F (pp)")
            if i == 1:
                a_.set_xlabel("λ = known share of the reference population (n = 24)")
    ax[0, 0].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    for e in ("pdf", "png"):
        fig.savefig(OUT / f"F20_1_lambda.{e}", dpi=200)


if __name__ == "__main__":
    main()
