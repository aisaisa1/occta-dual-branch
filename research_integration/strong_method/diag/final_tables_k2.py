"""Tables 1-2 with the K2 rows (CPU, read-only, 3060 only). Sources, arms and metrics IDENTICAL to final_tables.py
(FINAL_TABLES_VRDD.md), plus:
  F+K2     PO_LR features calibrated by K2 (causal EMA(0.9) per-dim moment calibration to DOCO train_info, carried across
           domains within a stream; d30/d31 code) -> ACC and energy AUROC of the calibrated logits
  VRDD+K2  ACC of F+K2, energy AUROC of K2(PO_LR_ALL)   (= d32 V+K2b)
Parity gate: DOCO+P1, VRDD-1x and VRDD-2x per-stream means must reproduce FINAL_TABLES_VRDD.md (<= 0.005).
Paired statistics over (stream, domain) units, seed-averaged: mean diff, wins, Wilcoxon p, sign-test p, streams positive.
  python -B research_integration/strong_method/diag/final_tables_k2.py > research_integration/FINAL_TABLES_K2.md
"""
import glob
import json
from pathlib import Path

import numpy as np
import torch
from scipy.stats import wilcoxon, binomtest
from sklearn.metrics import roc_auc_score

REPO = Path(__file__).resolve().parents[3]
R = "E:/DOCO_SM/runs"
ST = ["places365", "textures", "inaturalist", "sun", "ssb_hard", "ninco"]
SETS = {"Tabel 1: ImageNet-C (sev 5, 15 domain)": ("E:/DOCO_PREPROCESSING/FULL_TABLE1_CLEAN/P1", ["main", "seed2", "seed3"], 15),
        "Tabel 2: LAION-C (sev 3, 6 domain)": ("E:/DOCO_PREPROCESSING/LAION_P1/P1", ["L_main", "seed2_laion", "seed3_laion"], 6)}
HW = np.load(REPO / "research_integration/strong_method/diag/head_vitb_augreg2_wb.npz")
W = HW["W"].astype(np.float64); B = HW["b"].astype(np.float64); PINV = np.linalg.pinv(W)
st_ = torch.load(REPO / "research_integration/port_5080/source_stats_3060.pt", map_location="cpu", weights_only=False)
SD_SRC = st_["std"].double().numpy(); MU_SRC = st_["mean"].double().numpy()
ARMS = ["DOCO+P1", "VRDD-1x", "F+K2", "VRDD-2x", "VRDD+K2"]
REF = {  # FINAL_TABLES_VRDD.md stream means: (DOCO H, VRDD-1x H, VRDD-2x H)
    "Tabel 1: ImageNet-C (sev 5, 15 domain)": {"places365": (72.48, 72.78, 75.18), "textures": (74.18, 74.36, 75.44),
        "inaturalist": (77.63, 78.73, 79.18), "sun": (76.16, 77.05, 78.25), "ssb_hard": (65.44, 66.61, 66.29), "ninco": (71.45, 72.13, 73.11)},
    "Tabel 2: LAION-C (sev 3, 6 domain)": {"places365": (32.18, 34.09, 34.51), "textures": (29.33, 32.66, 33.47),
        "inaturalist": (26.02, 30.42, 31.70), "sun": (32.74, 34.78, 35.56), "ssb_hard": (33.08, 32.57, 32.36), "ninco": (29.48, 31.57, 31.10)}}


def lse(l):
    l = l.astype(np.float64); m = l.max(1); return m + np.log(np.exp(l - m[:, None]).sum(1))


H = lambda a, u: 2 * a * u / (a + u)  # noqa: E731


def doms(p):
    return [d.replace("\\", "/").split("/")[-1] for d in sorted(glob.glob(p + "/*")) if not d.endswith(".json")]


class K2:
    def __init__(s):
        s.mu = s.sd = None

    def __call__(s, L):
        f = (L.astype(np.float64) - B) @ PINV.T; out = np.empty_like(f)
        for i in range(0, len(f), 64):
            x = f[i:i + 64]; mu, sd = x.mean(0), x.std(0) + 1e-6
            s.mu = mu if s.mu is None else 0.9 * s.mu + 0.1 * mu
            s.sd = sd if s.sd is None else 0.9 * s.sd + 0.1 * sd
            out[i:i + 64] = (x - s.mu) / s.sd * SD_SRC + MU_SRC
        return out @ W.T + B


def collect(p1, tags, nd):
    arr = {}
    for st in ST:
        arr[st] = []
        for si, tag in enumerate(tags):
            rows = []; kf, ka = K2(), K2()
            for k in doms(f"{p1}/{st}/domains")[:nd]:
                z = np.load(f"{p1}/{st}/domains/{k}/samples.npz") if si == 0 else np.load(f"{R}/{tag}/{st}/A0/{k}/outputs.npz")
                L0, y = z["logits"], z["labels"]
                o1 = np.load(f"{R}/{tag}/{st}/PO_LR/{k}/outputs.npz"); assert (o1["labels"] == y).all()
                L1 = o1["logits"]; L2 = np.load(f"{R}/{tag}/{st}/PO_LR_ALL/{k}/outputs.npz")["logits"]
                LK1, LK2 = kf(L1), ka(L2)
                kn = y >= 0
                ac = lambda L: (L.argmax(1)[kn] == y[kn]).mean()  # noqa: E731
                au = lambda L: roc_auc_score(kn, lse(L))  # noqa: E731
                a0, a1, aK = ac(L0), ac(L1), ac(LK1)
                u0, u1, u2, uK1, uK2 = au(L0), au(L1), au(L2), au(LK1), au(LK2)
                rows.append([a0, u0, H(a0, u0), a1, u1, H(a1, u1), aK, uK1, H(aK, uK1), a1, u2, H(a1, u2), aK, uK2, H(aK, uK2)])
            arr[st].append(100 * np.array(rows))
    return arr


def fmt(v):
    return f"{np.mean(v):.2f} ± {np.std(v, ddof=1):.2f}"


def paired(arr, j_new, j_old, label):
    d = np.concatenate([np.mean(arr[st], 0)[:, j_new] - np.mean(arr[st], 0)[:, j_old] for st in ST])
    pos = [np.mean(np.mean(arr[st], 0)[:, j_new] - np.mean(arr[st], 0)[:, j_old]) > 0 for st in ST]
    w = int((d > 0).sum()); n = len(d)
    return (f"| {label} | {d.mean():+.2f} | {w}/{n} | {wilcoxon(d).pvalue:.1e} | "
            f"{binomtest(w, n - int((d == 0).sum())).pvalue:.1e} | {sum(pos)}/6 |")


def main():
    print("# Tabel 1–3 dengan baris K2 (3060 untuk Tabel 1–2; seed 1–3; AUROC energi; H = rata-rata harmonik per domain)\n")
    print("Dihasilkan oleh research_integration/strong_method/diag/final_tables_k2.py. Std antar-seed (ddof 1). "
          "Sumber, arm, dan metrik identik dengan FINAL_TABLES_VRDD.md; baris DOCO/VRDD direproduksi dan dicek (parity).")
    print("F+K2 = cabang klasifikasi VRDD (PO_LR) + kalibrasi momen EMA tanpa training (biaya ≈ 1× DOCO). "
          "VRDD+K2 = ACC dari F+K2, AUROC dari K2(PO_LR_ALL) (≈ 2× DOCO).")
    parity = {}
    for name, (p1, tags, nd) in SETS.items():
        arr = collect(p1, tags, nd)
        print(f"\n## {name}\n")
        print("| Stream | " + " | ".join(f"{a} ACC | AUROC | H" for a in ARMS) + " |")
        print("|---|" + "---|" * (3 * len(ARMS)))
        sms = []
        for st in ST:
            sm = np.array([s.mean(0) for s in arr[st]]); sms.append(sm)
            print(f"| {st} | " + " | ".join(fmt(sm[:, j]) for j in range(15)) + " |")
            ref = REF[name][st]; got = (sm[:, 2].mean(), sm[:, 5].mean(), sm[:, 11].mean())
            parity[f"{name}|{st}"] = max(abs(round(g, 2) - r) for g, r in zip(got, ref))
        allm = np.mean(sms, 0)
        print("| **Rata-rata** | " + " | ".join(fmt(allm[:, j]) for j in range(15)) + " |")
        print(f"\nBerpasangan atas unit (stream, domain), rata-rata seed (n = {6 * nd}):\n")
        print("| Perbandingan | selisih rata-rata | menang | Wilcoxon p | sign-test p | stream positif |")
        print("|---|---|---|---|---|---|")
        print(paired(arr, 8, 2, "H F+K2 − DOCO+P1"))
        print(paired(arr, 8, 5, "H F+K2 − VRDD-1x (efek K2)"))
        print(paired(arr, 14, 2, "H VRDD+K2 − DOCO+P1"))
        print(paired(arr, 14, 8, "H VRDD+K2 − F+K2 (nilai cabang kedua)"))
        print(paired(arr, 6, 3, "ACC F+K2 − VRDD-1x"))
    bad = {k: v for k, v in parity.items() if v > 0.005}
    print(f"\nParity vs FINAL_TABLES_VRDD.md (DOCO, VRDD-1x, VRDD-2x H per stream): max |diff| = {max(parity.values()):.3f}"
          + (f" — FAIL {bad}" if bad else " — PASS"))


if __name__ == "__main__":
    main()
