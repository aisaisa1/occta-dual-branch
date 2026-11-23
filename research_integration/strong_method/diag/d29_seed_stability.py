"""d29 (CPU): seed stability of the d26-d28 magnitude/direction read-outs. Definitions IDENTICAL to d28 (same W, b, pinv,
S = 31.5, energy, AUROC known-positive, r = ||f||, u = f/||f||). Pair PO_LR (FILTERED) | PO_LR_ALL (ALL), 3060 outputs,
seeds 1 (runs/main), 2, 3; six streams; Places365 = dev, the other five = held-out (descriptive only, no selection).
Per seed x stream: dAUROC energy, dAUROC magnitude-removed (unit), norm-only AUROC F/A, median norm ratio A/F knowns and
unknowns, mean norms F/A knowns and unknowns, ACC F, ACC of (r_A,u_F) and of (r_F,u_A), number of known predictions that
flip when only the magnitude is swapped, oracle (r_A,u_F) AUROC vs ALL AUROC.
Labels of every run are checked against the P1 list (same images, same order across seeds).
"""
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

R = Path(__file__).resolve().parents[3]
g = np.load(R / "research_integration/cgdc_mob/results/G1_SOURCE_FROZEN.npz")
W = g["W"].astype(np.float64); B = g["b"].astype(np.float64); PINV = np.linalg.pinv(W)
S = 31.5
STREAMS = ["places365", "textures", "inaturalist", "sun", "ssb_hard", "ninco"]
SEEDS = {1: "main", 2: "seed2", 3: "seed3"}


def lse(z):
    m = z.max(1, keepdims=True); return (np.log(np.exp(z - m).sum(1, keepdims=True)) + m)[:, 0]


def auc(s, kn):
    return 100 * roc_auc_score(kn.astype(int), s)


def ru(z):
    f = (z - B) @ PINV.T; r = np.linalg.norm(f, axis=1); return r, f / r[:, None]


def one(seed, st):
    P1 = Path(f"E:/DOCO_PREPROCESSING/FULL_TABLE1_CLEAN/P1/{st}/domains"); RUNS = Path(f"E:/DOCO_SM/runs/{SEEDS[seed]}/{st}")
    acc_rows = []
    for d in sorted(p.name for p in P1.iterdir()):
        y = np.load(P1 / d / "samples.npz")["labels"]; kn = y >= 0
        oF = np.load(RUNS / "PO_LR" / d / "outputs.npz"); oA = np.load(RUNS / "PO_LR_ALL" / d / "outputs.npz")
        if not (np.array_equal(oF["labels"], y) and np.array_equal(oA["labels"], y)):
            raise SystemExit(f"label/order mismatch {seed} {st} {d}")
        zF = oF["logits"].astype(np.float64); zA = oA["logits"].astype(np.float64)
        rF, uF = ru(zF); rA, uA = ru(zA)
        zAF = (rA[:, None] * uF) @ W.T + B; zFA = (rF[:, None] * uA) @ W.T + B
        pF = zF.argmax(1); pA = zA.argmax(1)
        acc = lambda p: 100 * float((p[kn] == y[kn]).mean())
        acc_rows.append({
            "acc_F": acc(pF), "acc_A": acc(pA), "acc_rAuF": acc(zAF.argmax(1)), "acc_rFuA": acc(zFA.argmax(1)),
            "flips_rAuF": int((zAF.argmax(1)[kn] != pF[kn]).sum()), "flips_rFuA": int((zFA.argmax(1)[kn] != pA[kn]).sum()),
            "n_known": int(kn.sum()),
            "auc_F": auc(lse(zF), kn), "auc_A": auc(lse(zA), kn),
            "unit_F": auc(lse(S * uF @ W.T + B), kn), "unit_A": auc(lse(S * uA @ W.T + B), kn),
            "norm_F": auc(rF, kn), "norm_A": auc(rA, kn), "auc_rAuF": auc(lse(zAF), kn),
            "rk_F": float(rF[kn].mean()), "ru_F": float(rF[~kn].mean()), "rk_A": float(rA[kn].mean()), "ru_A": float(rA[~kn].mean()),
            "ratio_k": float(np.median((rA / rF)[kn])), "ratio_u": float(np.median((rA / rF)[~kn]))})
    m = {k: (float(np.sum([r[k] for r in acc_rows])) if k.startswith(("flips", "n_known")) else float(np.mean([r[k] for r in acc_rows])))
         for k in acc_rows[0]}
    m["d_energy"] = m["auc_A"] - m["auc_F"]; m["d_unit"] = m["unit_A"] - m["unit_F"]; m["d_norm"] = m["norm_A"] - m["norm_F"]
    m["oracle_minus_ALL"] = m["auc_rAuF"] - m["auc_A"]; m["dacc_swap"] = m["acc_rAuF"] - m["acc_F"]
    return m


def main():
    res = {st: {s: one(s, st) for s in SEEDS} for st in STREAMS}
    keys = ["d_energy", "d_unit", "norm_F", "norm_A", "d_norm", "ratio_k", "ratio_u", "acc_F", "dacc_swap", "flips_rAuF",
            "oracle_minus_ALL"]
    summ = {}
    for st in STREAMS:
        v = {k: [res[st][s][k] for s in SEEDS] for k in keys}
        summ[st] = {k: {"mean": float(np.mean(x)), "sd": float(np.std(x, ddof=1)), "min": float(np.min(x)), "max": float(np.max(x))}
                    for k, x in v.items()}
        summ[st]["n_known_total"] = res[st][1]["n_known"]
        summ[st]["sign_d_energy_pos"] = sum(x > 0 for x in v["d_energy"])
        summ[st]["sign_d_norm_ge10"] = sum(x >= 10 for x in v["d_norm"])
        summ[st]["unit_share_lt_half"] = sum(u < 0.5 * e for u, e in zip(v["d_unit"], v["d_energy"]) if e > 0)
        summ[st]["oracle_within_0.5"] = sum(x >= -0.5 for x in v["oracle_minus_ALL"])
        summ[st]["ratio_u_lt_ratio_k"] = sum(a < b for a, b in zip(v["ratio_u"], v["ratio_k"]))
    out = {"per_seed": res, "summary": summ}
    (R / "research_integration/strong_method/logs/d29_seed_stability.json").write_text(json.dumps(out, indent=1))
    hdr = ["stream", "seed", "dE", "dUnit", "normF", "normA", "rk", "ru", "accF", "dAccSw", "flips", "orc-ALL"]
    print(" ".join(h.rjust(8) for h in hdr))
    for st in STREAMS:
        for s in SEEDS:
            m = res[st][s]
            print(f"{st[:8]:>8} {s:>8} " + " ".join(f"{m[k]:8.2f}" if k != "flips_rAuF" else f"{int(m[k]):8d}" for k in
                  ["d_energy", "d_unit", "norm_F", "norm_A", "ratio_k", "ratio_u", "acc_F", "dacc_swap", "flips_rAuF", "oracle_minus_ALL"]))
    print("\ncounts over 3 seeds: dE>0 | dNorm>=10 | dUnit<0.5dE | oracle>=ALL-0.5 | ratio_u<ratio_k")
    for st in STREAMS:
        s = summ[st]
        print(f"{st:>12}: {s['sign_d_energy_pos']} | {s['sign_d_norm_ge10']} | {s['unit_share_lt_half']} | {s['oracle_within_0.5']} | {s['ratio_u_lt_ratio_k']}")


if __name__ == "__main__":
    main()
