"""PART 20 X3 (CPU): mechanism regression (PREREG C.5).
dAUROC_domain = b_A * A_mean + b_off * ||mu_mix - mu_known|| + FE(stream x seed); all three variables z-scored within
stream-seed (FE absorbed), OLS without intercept, CI of b by cluster bootstrap over streams (B 10000, rng 0).
PACE (F -> F+K2): 06_mechanistic/mechanism_diagnostics.csv. Plug-in (OSTTA, EATA-UniEnt, DOCO; PART 10 logit dumps):
same definitions recomputed with posthoc.K2G and the PART 10 primary (A0-matched) source moments, energy score.
X3-R1 (confirmatory, IN-C 5 streams and LAION 6 separately): b_A < 0 and b_off > 0, both CIs exclude 0; p = max(p_A, p_off).
X3-R2 (exploratory): sign of b equal on >= 2 of 3 plug-in methods.
  python -B -m research_integration.port_5080.pace_final.part20_x3
"""
from __future__ import annotations

import csv
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from research_integration.port_5080.pace_final import part20_k2x as X
from research_integration.port_5080.pace_final import posthoc as PH
from research_integration.dual_backbone.final_system import lse
from research_integration.strong_method.diag import final_tables_k2 as FK

OUT = X.MIR / "20_part20"
K2P = Path(os.environ.get("K2P_ROOT", str(Path(os.environ["VRDD_5080_ROOT"]) / "K2_PLUGIN")))
PSTREAM = {"places365": "places365", "textures": "textures", "inaturalist": "inaturalist", "sun": "sun", "ssb_hard": "ssb-hard",
           "ninco": "ninco_ood_classes"}
PTIERS = {("imagenet_c", 1): X.T2.CORR_C, ("imagenet_c", 2): X.T2.CORR_C, ("imagenet_c", 3): X.T2.CORR_C, ("laion_c", 1): X.T2.CORR_L}
METHODS = ("ostta", "eataunient", "doco")


def zs(v):
    v = np.asarray(v, float); s = v.std()
    return (v - v.mean()) / s if s > 0 else np.zeros_like(v)


def design(rows):
    """rows: dicts with stream, seed, dauroc, A_mean, mu_off -> per-stream arrays (y, X) after within stream-seed z-scoring."""
    G = {}
    for r in rows:
        G.setdefault((r["stream"], r["seed"]), []).append(r)
    per = {}
    for (st, sd), rr in G.items():
        y = zs([r["dauroc"] for r in rr]); a = zs([r["A_mean"] for r in rr]); o = zs([r["mu_off"] for r in rr])
        per.setdefault(st, []).append((y, np.c_[a, o]))
    return {st: (np.concatenate([q[0] for q in v]), np.concatenate([q[1] for q in v])) for st, v in per.items()}


def ols(parts):
    y = np.concatenate([p[0] for p in parts]); Xm = np.concatenate([p[1] for p in parts])
    return np.linalg.lstsq(Xm, y, rcond=None)[0]


def regress(rows, B=10000, seed=0):
    D = design(rows); S = list(D)
    beta = ols([D[s] for s in S])
    rng = np.random.default_rng(seed); idx = rng.integers(0, len(S), (B, len(S)))
    bs = np.array([ols([D[S[i]] for i in row]) for row in idx])
    out = {}
    for j, nm in enumerate(("beta_A", "beta_off")):
        lo, hi = np.percentile(bs[:, j], [2.5, 97.5])
        p = max(2 * min((bs[:, j] <= 0).mean(), (bs[:, j] >= 0).mean()), 1 / B)
        out[nm] = {"est": float(beta[j]), "ci_lo": float(lo), "ci_hi": float(hi), "p": float(min(p, 1))}
    # within-stream correlations and sign counts per stream-seed
    G = {}
    for r in rows:
        G.setdefault((r["stream"], r["seed"]), []).append(r)
    cA, cO, nA, nO = [], [], 0, 0
    for rr in G.values():
        y = [r["dauroc"] for r in rr]
        ca = np.corrcoef([r["A_mean"] for r in rr], y)[0, 1]; co = np.corrcoef([r["mu_off"] for r in rr], y)[0, 1]
        cA.append(ca); cO.append(co); nA += int(ca < 0); nO += int(co > 0)
    out.update({"n_domains": len(rows), "n_stream_seed": len(G), "n_clusters": len(S), "mean_within_corr_A": float(np.nanmean(cA)),
                "mean_within_corr_off": float(np.nanmean(cO)), "n_stream_seed_corr_A_neg": nA, "n_stream_seed_corr_off_pos": nO})
    return out, D, beta


def pace_rows():
    rows = []
    with open(X.MIR / "06_mechanistic/mechanism_diagnostics.csv") as f:
        for r in csv.DictReader(f):
            rows.append({"benchmark": r["benchmark"], "stream": r["stream"], "seed": int(r["seed"]), "domain_index": int(r["domain_index"]),
                         "dauroc": float(r["dauroc"]), "A_mean": float(r["A_mean"]), "mu_off": float(r["mu_mix_minus_mu_known"])})
    return rows


def plugin_job(job):
    m, bn, sd, st = job
    sm = np.load(K2P / "source_moments.npz"); mu, sdv = sm["mu_A0"], sm["sd_A0"]
    d = K2P / "runs" / bn / m / f"s{sd}" / PSTREAM[st]
    if not (d / "STREAM.json").is_file():
        return [], f"{m} {bn} s{sd} {st}: no STREAM.json"
    PH.MU_SRC, PH.SD_SRC = mu, sdv
    K = PH.K2G(); rows = []
    for i, c in enumerate(PTIERS[(bn, sd)]):
        z = np.load(d / f"{i:02d}_{c}.npz"); L, y = z["logits"], z["labels"]; kn = y >= 0
        f = PH.feat(L); V = PH.to_logit(K(f))
        nb = len(y) // 64; fb = f[:nb * 64].reshape(nb, 64, -1); knb = kn[:nb * 64].reshape(nb, 64)
        mu_b = fb.mean(1); mk = np.array([fb[j][knb[j]].mean(0) for j in range(nb)])
        rows.append({"method": m, "benchmark": bn, "stream": st, "seed": sd, "domain_index": i,
                     "dauroc": 100 * (X.roc_auc_score(kn, lse(V)) - X.roc_auc_score(kn, lse(L))),
                     "A_mean": float(np.mean(sdv / K.sd)), "mu_off": float(np.mean(np.linalg.norm(mu_b - mk, axis=1)) / np.sqrt(f.shape[1]))})
    PH.MU_SRC, PH.SD_SRC = FK.MU_SRC, FK.SD_SRC
    return rows, None


def main():
    res = {"commit": X.git_head()}
    pr = pace_rows()
    figdata = {}
    for bn in ("imagenet_c", "laion_c"):
        rr = [r for r in pr if r["benchmark"] == bn and r["stream"] in X.CONF[bn]]
        o, D, beta = regress(rr)
        o["pass"] = o["beta_A"]["ci_hi"] < 0 and o["beta_off"]["ci_lo"] > 0
        o["p_rule"] = max(o["beta_A"]["p"], o["beta_off"]["p"])
        res[f"X3-R1|{bn}"] = o; figdata[bn] = (D, beta)
        if bn == "imagenet_c":
            res["desc|imagenet_c|6streams"] = regress([r for r in pr if r["benchmark"] == bn])[0]
    jobs = [(m, bn, sd, st) for m in METHODS for (bn, sd) in PTIERS for st in X.ST]
    prow, miss = [], []
    with ProcessPoolExecutor(8) as ex:
        for rr, why in ex.map(plugin_job, jobs):
            prow += rr; miss += [why] if why else []
    X.wcsv(OUT / "X3_plugin_mechanism.csv", prow)
    for m in METHODS:
        for bn in ("imagenet_c", "laion_c"):
            rr = [r for r in prow if r["method"] == m and r["benchmark"] == bn and r["stream"] in X.CONF[bn]]
            if len({r["stream"] for r in rr}) < 2:
                res[f"plugin|{m}|{bn}"] = {"status": "BLOCKED/insufficient", "n": len(rr)}
                continue
            res[f"plugin|{m}|{bn}"] = regress(rr)[0]
    for bn in ("imagenet_c", "laion_c"):
        sA = [np.sign(res[f"plugin|{m}|{bn}"]["beta_A"]["est"]) for m in METHODS if "beta_A" in res[f"plugin|{m}|{bn}"]]
        sO = [np.sign(res[f"plugin|{m}|{bn}"]["beta_off"]["est"]) for m in METHODS if "beta_off" in res[f"plugin|{m}|{bn}"]]
        res[f"X3-R2|{bn}"] = {"n_methods": len(sA), "n_beta_A_neg": int(sum(s < 0 for s in sA)), "n_beta_off_pos": int(sum(s > 0 for s in sO)),
                              "pass_exploratory": sum(s < 0 for s in sA) >= 2 and sum(s > 0 for s in sO) >= 2}
    res["plugin_missing"] = miss
    (OUT / "X3_rules.json").write_text(json.dumps(res, indent=1, default=lambda o: o.item()))
    rows = []
    for k, v in res.items():
        if isinstance(v, dict) and "beta_A" in v:
            rows.append({"model": k, **{f"{b}_{q}": v[b][q] for b in ("beta_A", "beta_off") for q in ("est", "ci_lo", "ci_hi", "p")},
                         **{q: v[q] for q in ("n_domains", "n_stream_seed", "n_clusters", "mean_within_corr_A", "mean_within_corr_off",
                                               "n_stream_seed_corr_A_neg", "n_stream_seed_corr_off_pos")}})
    X.wcsv(OUT / "X3_regression.csv", rows)
    L = ["# X3: regresi mekanisme ΔAUROC(F→F+K2) ~ A_mean + ‖μ_mix − μ_known‖ (z-score dalam stream-seed)", "",
         "| model | β_A [CI] p | β_off [CI] p | domain / stream-seed / cluster | korelasi dalam stream (A, off) | stream-seed tanda sesuai (A<0, off>0) |",
         "|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['model']} | {r['beta_A_est']:+.3f} [{r['beta_A_ci_lo']:+.3f}, {r['beta_A_ci_hi']:+.3f}] {r['beta_A_p']:.4f} | "
                 f"{r['beta_off_est']:+.3f} [{r['beta_off_ci_lo']:+.3f}, {r['beta_off_ci_hi']:+.3f}] {r['beta_off_p']:.4f} | "
                 f"{r['n_domains']} / {r['n_stream_seed']} / {r['n_clusters']} | {r['mean_within_corr_A']:+.2f}, {r['mean_within_corr_off']:+.2f} | "
                 f"{r['n_stream_seed_corr_A_neg']}, {r['n_stream_seed_corr_off_pos']} dari {r['n_stream_seed']} |")
    L += ["", "X3-R1 (konfirmatori): " + "; ".join(f"{bn}: {'LOLOS syarat CI' if res[f'X3-R1|{bn}']['pass'] else 'GAGAL'} (p aturan {res[f'X3-R1|{bn}']['p_rule']:.4f})" for bn in ("imagenet_c", "laion_c")),
          "X3-R2 (eksploratif): " + "; ".join(f"{bn}: β_A<0 pada {res[f'X3-R2|{bn}']['n_beta_A_neg']}/{res[f'X3-R2|{bn}']['n_methods']}, β_off>0 pada {res[f'X3-R2|{bn}']['n_beta_off_pos']}/{res[f'X3-R2|{bn}']['n_methods']}" for bn in ("imagenet_c", "laion_c")),
          "", "Catatan: plug-in IN-C = seed 1-3 (tier B1, B3), LAION = seed 1 saja (tier B2); skor energi; momen sumber A0-matched (PART 10 primer).",
          f"Plug-in yang hilang: {miss if miss else 'tidak ada'}"]
    (OUT / "X3_TABLE.md").write_text("\n".join(L) + "\n")
    figure(figdata)
    print(json.dumps({k: v for k, v in res.items() if k.startswith("X3")}, indent=1, default=lambda o: o.item()))


def figure(fd):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 2, figsize=(8.6, 6.6))
    for i, bn in enumerate(("imagenet_c", "laion_c")):
        D, beta = fd[bn]
        y = np.concatenate([D[s][0] for s in D]); Xm = np.concatenate([D[s][1] for s in D])
        for j, (nm, other) in enumerate((("A_mean (z, within stream-seed)", 1), ("‖μ_mix − μ_known‖ (z)", 0))):
            # partial residual plot: y - beta_other * x_other vs x_j
            yr = y - beta[other] * Xm[:, other]
            a_ = ax[i, j]
            a_.scatter(Xm[:, j], yr, s=5, alpha=0.35, color="#1f77b4" if j == 0 else "#d62728", lw=0)
            xs = np.linspace(Xm[:, j].min(), Xm[:, j].max(), 10); a_.plot(xs, beta[j] * xs, "k-", lw=1.2)
            a_.set_xlabel(nm, fontsize=9); a_.set_ylabel("ΔAUROC (z, partial)", fontsize=9)
            a_.set_title(f"{'ImageNet-C (5 streams)' if bn == 'imagenet_c' else 'LAION-C (6 streams)'}: β = {beta[j]:+.2f}", fontsize=9)
    fig.tight_layout()
    for e in ("pdf", "png"):
        fig.savefig(OUT / f"F20_3_within_stream.{e}", dpi=200)


if __name__ == "__main__":
    main()
