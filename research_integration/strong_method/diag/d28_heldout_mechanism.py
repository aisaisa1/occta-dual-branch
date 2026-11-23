"""d28 (CPU): does the Places365 magnitude mechanism (d26c/d27) hold on the held-out streams? 3060 outputs, seed 1,
pair PO_LR (FILTERED) | PO_LR_ALL (ALL), 15 domains per stream. Predictions fixed BEFORE running (from Places365):
  P1 magnitude carries the detection gain: gain_unit (energy with magnitude removed) < 0.5 * gain_energy
  P2 norm becomes informative only under ALL: AUROC(||f||) ALL - FILTERED >= +10
  P3 oracle composition r_A*u_F: ACC within 0.10 of FILTERED and AUROC >= AUROC(ALL) - 0.5
Reported per stream with counts of streams satisfying each; streams where the ALL energy gain itself is small are noted.
"""
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

R = Path(__file__).resolve().parents[3]
g = np.load(R / "research_integration/cgdc_mob/results/G1_SOURCE_FROZEN.npz")
W = g["W"].astype(np.float64); B = g["b"].astype(np.float64); PINV = np.linalg.pinv(W)
WN = W / np.linalg.norm(W, axis=1, keepdims=True)
S = 31.5
STREAMS = ["places365", "textures", "inaturalist", "sun", "ssb_hard", "ninco"]


def lse(z):
    m = z.max(1, keepdims=True); return (np.log(np.exp(z - m).sum(1, keepdims=True)) + m)[:, 0]


def auc(s, kn):
    return 100 * roc_auc_score(kn.astype(int), s)


def ru(z):
    f = (z - B) @ PINV.T; r = np.linalg.norm(f, axis=1); return r, f / r[:, None]


def stream(st):
    P1 = Path(f"E:/DOCO_PREPROCESSING/FULL_TABLE1_CLEAN/P1/{st}/domains"); RUNS = Path(f"E:/DOCO_SM/runs/main/{st}")
    keys = ["acc_F", "acc_A", "auc_F", "auc_A", "unit_F", "unit_A", "norm_F", "norm_A", "acc_rAuF", "auc_rAuF",
            "cos_k", "agree_k", "ratio_k", "ratio_u"]
    rows = {k: [] for k in keys}
    for d in sorted(p.name for p in P1.iterdir()):
        y = np.load(P1 / d / "samples.npz")["labels"]; kn = y >= 0
        zF = np.load(RUNS / "PO_LR" / d / "outputs.npz")["logits"].astype(np.float64)
        zA = np.load(RUNS / "PO_LR_ALL" / d / "outputs.npz")["logits"].astype(np.float64)
        assert len(zF) == len(zA) == len(y)
        rF, uF = ru(zF); rA, uA = ru(zA)
        zc = (rA[:, None] * uF) @ W.T + B
        acc = lambda z: 100 * float((z[kn].argmax(1) == y[kn]).mean())
        vals = {"acc_F": acc(zF), "acc_A": acc(zA), "auc_F": auc(lse(zF), kn), "auc_A": auc(lse(zA), kn),
                "unit_F": auc(lse(S * uF @ W.T + B), kn), "unit_A": auc(lse(S * uA @ W.T + B), kn),
                "norm_F": auc(rF, kn), "norm_A": auc(rA, kn), "acc_rAuF": acc(zc), "auc_rAuF": auc(lse(zc), kn),
                "cos_k": float((uF * uA).sum(1)[kn].mean()), "agree_k": 100 * float((zF[kn].argmax(1) == zA[kn].argmax(1)).mean()),
                "ratio_k": float(np.median((rA / rF)[kn])), "ratio_u": float(np.median((rA / rF)[~kn]))}
        for k, v in vals.items():
            rows[k].append(v)
    m = {k: float(np.mean(v)) for k, v in rows.items()}
    m["gain_energy"] = m["auc_A"] - m["auc_F"]; m["gain_unit"] = m["unit_A"] - m["unit_F"]; m["gain_norm"] = m["norm_A"] - m["norm_F"]
    m["P1"] = m["gain_energy"] > 0 and m["gain_unit"] < 0.5 * m["gain_energy"]
    m["P2"] = m["gain_norm"] >= 10
    m["P3"] = abs(m["acc_rAuF"] - m["acc_F"]) <= 0.10 and m["auc_rAuF"] >= m["auc_A"] - 0.5
    return m


def main():
    out = {st: stream(st) for st in STREAMS}
    held = STREAMS[1:]
    out["_counts_heldout"] = {p: sum(out[s][p] for s in held) for p in ("P1", "P2", "P3")}
    (R / "research_integration/strong_method/logs/d28_heldout_mechanism.json").write_text(json.dumps(out, indent=1))
    cols = ["acc_F", "acc_A", "auc_F", "auc_A", "gain_energy", "gain_unit", "norm_F", "norm_A", "acc_rAuF", "auc_rAuF", "ratio_k", "ratio_u", "agree_k"]
    print("stream".ljust(12), " ".join(c[:9].rjust(9) for c in cols), " P1 P2 P3")
    for st in STREAMS:
        m = out[st]
        print(st.ljust(12), " ".join(f"{m[c]:9.2f}" for c in cols), "", *("Y " if m[p] else "n " for p in ("P1", "P2", "P3")))
    print("held-out counts", out["_counts_heldout"])


if __name__ == "__main__":
    main()
