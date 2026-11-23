"""d31 (CPU): H-score of VRDD (2 adapted branches) vs FILTERED + K2 (one branch + training-free causal EMA moment
calibration, d30). 3060 outputs, seeds 1-3, 15 domains, six streams. H per domain = 2*ACC*AUROC/(ACC+AUROC), then mean.
  F      : PO_LR logits (ACC and energy AUROC)
  F+K2   : PO_LR features calibrated by K2 (d30, identical code) -> ACC and energy AUROC of the calibrated logits
  VRDD   : ACC of PO_LR, energy AUROC of PO_LR_ALL (the VRDD K=1 pairing)
Criterion fixed BEFORE running (= FREEZE_DB1_SYSTEM claim rule adapted): the second branch is justified only if
H(VRDD) - H(F+K2) >= +1.0 on Places365 (dev, mean of 3 seeds) AND the mean over seeds is > 0 on >= 3/4 ImageNet-C test
streams (Textures, iNaturalist, SUN, NINCO). SSB-Hard reported, not gated. Cost: VRDD ~2.1x DOCO (measured), F+K2 ~1.0x.
"""
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score
import importlib.util

R = Path(__file__).resolve().parents[3]
spec = importlib.util.spec_from_file_location("d30", R / "research_integration/strong_method/diag/d30_calibration.py")
C = importlib.util.module_from_spec(spec); spec.loader.exec_module(C)
TEST = ["textures", "inaturalist", "sun", "ninco"]


def h(a, u):
    return 2 * a * u / (a + u)


def run(seed, st):
    rows = []
    ema_mu = ema_sd = None
    for d in C.domains(st):
        y, fF, fA = C.load(seed, st, d); kn = y >= 0
        k2 = np.empty_like(fF)
        for b in range(len(y) // 64):
            s = slice(b * 64, (b + 1) * 64); f = fF[s]
            mu, sd = f.mean(0), f.std(0) + 1e-6
            ema_mu = mu if ema_mu is None else 0.9 * ema_mu + 0.1 * mu
            ema_sd = sd if ema_sd is None else 0.9 * ema_sd + 0.1 * sd
            k2[s] = (f - ema_mu) / ema_sd * C.SD_SRC + C.MU_SRC
        zF = fF @ C.W.T + C.B; zA = fA @ C.W.T + C.B; zK = k2 @ C.W.T + C.B
        acc = lambda z: 100 * float((z[kn].argmax(1) == y[kn]).mean())
        au = lambda z: 100 * roc_auc_score(kn.astype(int), C.lse(z))
        aF, aK, uF, uK, uA = acc(zF), acc(zK), au(zF), au(zK), au(zA)
        rows.append({"acc_F": aF, "auc_F": uF, "H_F": h(aF, uF), "acc_K2": aK, "auc_K2": uK, "H_K2": h(aK, uK),
                     "auc_A": uA, "H_VRDD": h(aF, uA)})
    return rows


def main():
    out, summ = {}, {}
    for st in C.STREAMS:
        per_seed = {s: run(s, st) for s in C.SEEDS}
        out[st] = per_seed
        seeds = {}
        for s, rows in per_seed.items():
            m = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
            d = [r["H_VRDD"] - r["H_K2"] for r in rows]
            m["dH_VRDD_K2"] = float(np.mean(d)); m["domains_up"] = int(sum(x > 0 for x in d))
            m["dH_VRDD_F"] = m["H_VRDD"] - m["H_F"]; m["dH_K2_F"] = m["H_K2"] - m["H_F"]
            seeds[s] = m
        all_d = [r["H_VRDD"] - r["H_K2"] for rows in per_seed.values() for r in rows]
        summ[st] = {"seeds": seeds, "dH_VRDD_K2_mean": float(np.mean([seeds[s]["dH_VRDD_K2"] for s in seeds])),
                    "dH_VRDD_K2_sd_seeds": float(np.std([seeds[s]["dH_VRDD_K2"] for s in seeds], ddof=1)),
                    "units_up": f"{sum(x > 0 for x in all_d)}/{len(all_d)}",
                    "dH_K2_F_mean": float(np.mean([seeds[s]["dH_K2_F"] for s in seeds])),
                    "dH_VRDD_F_mean": float(np.mean([seeds[s]["dH_VRDD_F"] for s in seeds]))}
    dev_ok = summ["places365"]["dH_VRDD_K2_mean"] >= 1.0
    test_pos = sum(summ[s]["dH_VRDD_K2_mean"] > 0 for s in TEST)
    verdict = {"dev_dH_ge_1": dev_ok, "test_streams_positive": f"{test_pos}/4", "justified": dev_ok and test_pos >= 3}
    res = {"summary": summ, "verdict": verdict}
    (R / "research_integration/strong_method/logs/d31_vrdd_vs_k2.json").write_text(json.dumps({"summary": summ, "verdict": verdict, "per_domain": out}, indent=1))
    print("stream        H_F    H_F+K2  H_VRDD | dH VRDD-K2 (sd seeds)  units up | dH K2-F  dH VRDD-F")
    for st in C.STREAMS:
        s = summ[st]; m = lambda k: np.mean([s["seeds"][x][k] for x in s["seeds"]])
        print(f"{st:12} {m('H_F'):6.2f}  {m('H_K2'):6.2f}  {m('H_VRDD'):6.2f} | {s['dH_VRDD_K2_mean']:+6.2f} ({s['dH_VRDD_K2_sd_seeds']:.2f})  {s['units_up']:>7} | {s['dH_K2_F_mean']:+6.2f}  {s['dH_VRDD_F_mean']:+6.2f}")
    print("VERDICT", verdict)


if __name__ == "__main__":
    main()
