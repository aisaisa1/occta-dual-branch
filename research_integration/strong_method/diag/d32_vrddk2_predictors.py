"""d32 (CPU, 3060, seeds 1-3, six streams x 15 domains = 270 units). All decisions below fixed BEFORE running.
Part 1 VRDD+K2: K2 (d30: causal EMA(0.9) per-dim moment calibration to DOCO train_info) applied to the ALL-branch features
  for the score. Systems (H per domain):  F+K2 | VRDD (ACC F, AUROC A) | V+K2a (ACC F, AUROC K2(A)) | V+K2b (ACC K2(F), AUROC K2(A))
Part 2 label-free predictors of D = AUROC(A) - AUROC(K2(F)) per unit (no labels used in any statistic):
  s1 ratio    median r_A/r_F over all samples of the domain
  s2 bimod    Ashman D of the energy under A minus Ashman D under K2(F) (2-component split by KMeans, D = |m1-m2|*sqrt2/sqrt(s1^2+s2^2))
  s3 rankcorr 1 - Spearman(energy A, energy K2(F))   (how much new ranking the ALL branch brings)
  s4 drift    1 - prediction agreement F vs A
  s5 admit    fraction admitted by the FILTERED branch routing (used mask)
  s6 dstd     std(energy A) - std(energy K2(F))
Evaluation: Spearman(s, D) on Places units (dev) and on held-out units pooled; a statistic is "useful" iff |rho_dev| >= 0.4
and rho_heldout has the same sign with |rho| >= 0.2. Selection rule for the best dev statistic: threshold = value that maximises
mean H on Places units when choosing A-score if (s > t) [or < t by the sign of rho_dev], else K2(F)-score; applied unchanged
to held-out. Reported: held-out mean H of always-K2, always-A (VRDD), selected, and per-unit oracle; SSB-Hard separately.
"""
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.cluster import KMeans
from sklearn.metrics import roc_auc_score
import importlib.util

R = Path(__file__).resolve().parents[3]
spec = importlib.util.spec_from_file_location("d30", R / "research_integration/strong_method/diag/d30_calibration.py")
C = importlib.util.module_from_spec(spec); spec.loader.exec_module(C)
STATS = ["s1_ratio", "s2_bimod", "s3_rankcorr", "s4_drift", "s5_admit", "s6_dstd"]


def h(a, u):
    return 2 * a * u / (a + u)


def ashman(e):
    lab = KMeans(2, n_init=3, random_state=0).fit_predict(e.reshape(-1, 1))
    a, b = e[lab == 0], e[lab == 1]
    return abs(a.mean() - b.mean()) * np.sqrt(2) / np.sqrt(a.var() + b.var() + 1e-12)


class EMA:
    def __init__(s):
        s.mu = s.sd = None

    def apply(s, f):
        out = np.empty_like(f)
        for b in range(len(f) // 64):
            x = f[b * 64:(b + 1) * 64]; mu, sd = x.mean(0), x.std(0) + 1e-6
            s.mu = mu if s.mu is None else 0.9 * s.mu + 0.1 * mu
            s.sd = sd if s.sd is None else 0.9 * s.sd + 0.1 * sd
            out[b * 64:(b + 1) * 64] = (x - s.mu) / s.sd * C.SD_SRC + C.MU_SRC
        return out


def units(seed, st):
    eF, eA = EMA(), EMA(); rows = []
    base = Path(f"E:/DOCO_SM/runs/{C.SEEDS[seed]}/{st}")
    for d in C.domains(st):
        y, fF, fA = C.load(seed, st, d); kn = y >= 0
        used = np.load(base / "PO_LR" / d / "outputs.npz")["used"].astype(bool)
        kF, kA = eF.apply(fF), eA.apply(fA)
        z = {n: f @ C.W.T + C.B for n, f in (("F", fF), ("A", fA), ("KF", kF), ("KA", kA))}
        E = {n: C.lse(v) for n, v in z.items()}
        acc = {n: 100 * float((z[n][kn].argmax(1) == y[kn]).mean()) for n in ("F", "KF")}
        au = {n: 100 * roc_auc_score(kn.astype(int), E[n]) for n in E}
        rF, rA = np.linalg.norm(fF, axis=1), np.linalg.norm(fA, axis=1)
        rows.append({"seed": seed, "stream": st, "domain": d,
                     "H_K2": h(acc["KF"], au["KF"]), "H_VRDD": h(acc["F"], au["A"]),
                     "H_VK2a": h(acc["F"], au["KA"]), "H_VK2b": h(acc["KF"], au["KA"]),
                     "acc_F": acc["F"], "acc_KF": acc["KF"], "auc_A": au["A"], "auc_KF": au["KF"], "auc_KA": au["KA"],
                     "D": au["A"] - au["KF"],
                     "s1_ratio": float(np.median(rA / rF)), "s2_bimod": ashman(E["A"]) - ashman(E["KF"]),
                     "s3_rankcorr": 1 - float(spearmanr(E["A"], E["KF"]).correlation),
                     "s4_drift": 1 - float((z["F"].argmax(1) == z["A"].argmax(1)).mean()),
                     "s5_admit": float(used.mean()), "s6_dstd": float(E["A"].std() - E["KF"].std())})
    return rows


def main():
    U = [r for st in C.STREAMS for s in C.SEEDS for r in units(s, st)]
    dev = [u for u in U if u["stream"] == "places365"]; held = [u for u in U if u["stream"] != "places365"]
    ssb = [u for u in U if u["stream"] == "ssb_hard"]
    out = {"part1": {}, "part2": {}}
    for st in C.STREAMS:
        us = [u for u in U if u["stream"] == st]
        out["part1"][st] = {k: float(np.mean([u[k] for u in us])) for k in ("H_K2", "H_VRDD", "H_VK2a", "H_VK2b", "auc_A", "auc_KA", "auc_KF")}
    rho = {}
    for s in STATS:
        rd = spearmanr([u[s] for u in dev], [u["D"] for u in dev]).correlation
        rh = spearmanr([u[s] for u in held], [u["D"] for u in held]).correlation
        rs = spearmanr([u[s] for u in ssb], [u["D"] for u in ssb]).correlation
        rho[s] = {"rho_dev": float(rd), "rho_heldout": float(rh), "rho_ssb": float(rs),
                  "useful": bool(abs(rd) >= 0.4 and np.sign(rh) == np.sign(rd) and abs(rh) >= 0.2)}
    out["part2"]["rho"] = rho
    best = max(STATS, key=lambda s: abs(rho[s]["rho_dev"]))
    sign = np.sign(rho[best]["rho_dev"])
    cand = sorted({u[best] for u in dev})
    def sel_H(us, t):
        return float(np.mean([u["H_VRDD"] if sign * u[best] > sign * t else u["H_K2"] for u in us]))
    t = max(cand + [min(cand) - 1, max(cand) + 1], key=lambda t: sel_H(dev, t))
    def report(us):
        return {"always_K2": float(np.mean([u["H_K2"] for u in us])), "always_VRDD": float(np.mean([u["H_VRDD"] for u in us])),
                "selected": sel_H(us, t), "oracle": float(np.mean([max(u["H_K2"], u["H_VRDD"]) for u in us])),
                "frac_choose_A": float(np.mean([sign * u[best] > sign * t for u in us]))}
    out["part2"]["selection"] = {"statistic": best, "sign": int(sign), "threshold": float(t), "dev": report(dev),
                                  "heldout": report(held), "ssb_hard": report(ssb),
                                  "per_stream": {st: report([u for u in U if u["stream"] == st]) for st in C.STREAMS}}
    (R / "research_integration/strong_method/logs/d32_vrddk2_predictors.json").write_text(json.dumps({**out, "units": U}, indent=1))
    print("PART 1  H (mean 3 seeds):  F+K2 | VRDD | V+K2a (accF, aucK2A) | V+K2b (accK2F, aucK2A)   AUROC: A | K2(A) | K2(F)")
    for st, m in out["part1"].items():
        print(f"{st:12} {m['H_K2']:6.2f} | {m['H_VRDD']:6.2f} | {m['H_VK2a']:6.2f} | {m['H_VK2b']:6.2f}    {m['auc_A']:6.2f} | {m['auc_KA']:6.2f} | {m['auc_KF']:6.2f}")
    print("\nPART 2  Spearman with D = AUROC(A) - AUROC(K2(F)):  dev | held-out | ssb   useful")
    for s, r in rho.items():
        print(f"{s:12} {r['rho_dev']:+.2f} | {r['rho_heldout']:+.2f} | {r['rho_ssb']:+.2f}   {r['useful']}")
    print("\nselection by", best, "threshold", round(t, 4), "(set on Places only)")
    for k in ("dev", "heldout", "ssb_hard"):
        print(k, json.dumps({a: round(b, 3) for a, b in out["part2"]["selection"][k].items()}))


if __name__ == "__main__":
    main()
