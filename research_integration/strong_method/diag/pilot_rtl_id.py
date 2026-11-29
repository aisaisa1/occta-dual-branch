"""R1 / RTL identification (PILOT_RTL_ID.md, frozen): online test-time linear score recalibration. CPU, 3060 stored logits.
  python -B -m research_integration.strong_method.diag.pilot_rtl_id dev   > research_integration/strong_method/logs/pilot_rtl_dev.md
  python -B -m research_integration.strong_method.diag.pilot_rtl_id laion > research_integration/strong_method/logs/pilot_rtl_laion.md
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon
from sklearn.metrics import roc_auc_score

from research_integration.dual_backbone.final_system import RunningZ, hm, logsm, lse
from research_integration.strong_method.diag import final_tables_k2 as FK
from research_integration.strong_method.diag.pilot_det3_id import BENCH, DROOT, REPO, RUNS, ST

BS, RHO, LAM = 64, 0.99, 1e-3   # frozen in the spec


class K2F(FK.K2):
    """Same K2 as final_tables_k2.K2; also returns the calibrated features."""

    def __call__(s, L):
        f = (L.astype(np.float64) - FK.B) @ FK.PINV.T
        out = np.empty_like(f)
        for i in range(0, len(f), BS):
            x = f[i:i + BS]; mu, sd = x.mean(0), x.std(0) + 1e-6
            s.mu = mu if s.mu is None else 0.9 * s.mu + 0.1 * mu
            s.sd = sd if s.sd is None else 0.9 * s.sd + 0.1 * sd
            out[i:i + BS] = (x - s.mu) / s.sd * FK.SD_SRC + FK.MU_SRC
        return out, out @ FK.W.T + FK.B


class RTL:
    """Online ridge projection of the energy on the features; EMA(rho) sufficient statistics, update before scoring."""

    def __init__(s):
        s.w = None

    def __call__(s, F, e):
        out = np.empty_like(e); r2 = []
        for i in range(0, len(e), BS):
            x, y = F[i:i + BS], e[i:i + BS]
            if s.w is None:
                s.w, s.sf, s.se = 0.0, np.zeros(x.shape[1]), 0.0
                s.sff, s.sfe = np.zeros((x.shape[1], x.shape[1])), np.zeros(x.shape[1])
            s.w = RHO * s.w + len(x); s.sf = RHO * s.sf + x.sum(0); s.se = RHO * s.se + y.sum()
            s.sff = RHO * s.sff + x.T @ x; s.sfe = RHO * s.sfe + x.T @ y
            mf, me = s.sf / s.w, s.se / s.w
            C = s.sff / s.w - np.outer(mf, mf); c = s.sfe / s.w - mf * me
            lam = LAM * np.trace(C) / len(mf)
            beta = np.linalg.solve(C + lam * np.eye(len(mf)), c)
            out[i:i + BS] = (x - mf) @ beta + me
            r2.append(float(np.corrcoef(out[i:i + BS], y)[0, 1]) if y.std() > 0 else np.nan)
        return out, float(np.nanmean(r2))


ARMS = {"T": ("eA", "eD"), "T-R": ("rA", "eD"), "P": ("eV", "eD"), "P-R": ("rV", "eD"),
        "A-only": ("eA",), "A-only-R": ("rA",)}


def run(stage):
    bench, tags, keys = BENCH[stage]
    res = {a: {} for a in ARMS}
    corr = {"A": [], "V": []}
    for st in ST:
        for sd in (1, 2, 3):
            kV, kA, rV, rA = K2F(), K2F(), RTL(), RTL()
            Z = {a: {s: RunningZ() for s in src} for a, src in ARMS.items()}
            for k in keys:
                zl = np.load(RUNS / tags[sd] / st / "PO_LR" / k / "outputs.npz")
                za = np.load(RUNS / tags[sd] / st / "PO_LR_ALL" / k / "outputs.npz")
                dz = np.load(DROOT / bench / st / f"{k}.npz")
                y = zl["labels"]
                assert np.array_equal(za["labels"], y) and np.array_equal(dz["labels"], y), (st, sd, k)
                FV, V = kV(zl["logits"]); FA, A = kA(za["logits"]); Ld = dz["logits"]
                E = {"eV": lse(V), "eA": lse(A), "eD": lse(Ld)}
                E["rV"], cv = rV(FV, E["eV"]); E["rA"], ca = rA(FA, E["eA"])
                corr["V"].append(cv); corr["A"].append(ca)
                kn = y >= 0
                acc = float((((logsm(V) + logsm(Ld)) / 2).argmax(1)[kn] == y[kn]).mean())
                for a, src in ARMS.items():
                    s = sum(Z[a][x](E[x]) for x in src)
                    auc = float(roc_auc_score(kn, s))
                    res[a].setdefault((st, k), []).append((100 * acc, 100 * auc, 100 * hm(acc, auc)))
            print(f"{st} s{sd} done", file=sys.stderr, flush=True)
    return res, corr


def report(stage, res, corr):
    P = print
    U = {a: np.array([np.mean(v, 0) for _, v in sorted(res[a].items())]) for a in ARMS}
    n = len(U["T"]); ks = sorted(res["T"])
    P(f"# R1 / RTL identification (PILOT_RTL_ID.md), RTX 3060, {BENCH[stage][0]}, seeds 1-3, ratio 0.50\n")
    P(f"Unit = (stream, domain), seed mean, {n} units. Class = (logsm V + logsm D)/2 in every arm (ACC identical).\n")
    P("| Arm | score | ACC | AUROC | H |"); P("|---|---|---|---|---|")
    for a, src in ARMS.items():
        m = U[a].mean(0)
        P(f"| {a} | {' + '.join('Z(' + s + ')' for s in src)} | {m[0]:.2f} | {m[1]:.2f} | {m[2]:.2f} |")
    P("\n| Contrast | dAUROC | dH | wins | Wilcoxon p |"); P("|---|---|---|---|---|")
    out = {}
    for x, z in (("T-R", "T"), ("P-R", "P"), ("A-only-R", "A-only"), ("P", "T")):
        d = U[x][:, 2] - U[z][:, 2]; du = U[x][:, 1] - U[z][:, 1]
        p = wilcoxon(d)[1] if np.any(d != 0) else 1.0
        out[f"{x}-{z}"] = (float(d.mean()), int((d > 0).sum()))
        P(f"| {x} - {z} | {du.mean():+.2f} | {d.mean():+.2f} | {int((d > 0).sum())}/{n} | {p:.1e} |")
    P("\n### Per stream dH\n"); P("| Stream | (T-R) - T | (P-R) - P |"); P("|---|---|---|")
    for st in ST:
        ix = [i for i, u in enumerate(ks) if u[0] == st]
        P(f"| {st} | {(U['T-R'][ix, 2] - U['T'][ix, 2]).mean():+.2f} | {(U['P-R'][ix, 2] - U['P'][ix, 2]).mean():+.2f} |")
    P(f"\nMean per-batch Pearson r(s_hat, energy): A {np.mean(corr['A']):.3f}, V {np.mean(corr['V']):.3f}\n")
    verdict = {}
    for name, key in (("R1-TRIADE", "T-R-T"), ("R1-PACE", "P-R-P")):
        d, w = out[key]
        if stage == "dev":
            verdict[name] = "GO" if (d >= 0.30 and w >= 60) else "NO-GO"
            rule = ">= +0.30 with >= 60/90"
        else:
            verdict[name] = "CONFIRMED" if (d > 0 and w >= 20) else "NOT CONFIRMED"
            rule = "> 0 with >= 20/36"
        P(f"- **{name}**: {d:+.2f} H ({w}/{n}); criterion {rule} -> **{verdict[name]}**")
    with open(REPO / f"research_integration/strong_method/logs/pilot_rtl_{stage}.json", "w", encoding="utf-8",
              newline="\n") as fh:
        fh.write(json.dumps({"means": {a: U[a].mean(0).tolist() for a in ARMS}, "contrasts": out,
                             "corr": {k: float(np.mean(v)) for k, v in corr.items()}, "verdict": verdict}, indent=1))


if __name__ == "__main__":
    stg = sys.argv[1]
    assert stg in BENCH
    report(stg, *run(stg))
