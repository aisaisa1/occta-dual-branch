"""Capacity control for the update-set conflict (CPU, read-only, descriptive; no selection). 3060 runs.
Question: is the detection gain of the decoupled detector (PO_LR_ALL) due to its update set (ALL) or merely to a second
prompt / model (more capacity, ensemble)? Same images and order in every arm of a seed (labels asserted equal).
Detectors (energy, AUROC, known = positive):
  F1     PO_LR                       1 prompt, FILTERED
  A1     PO_LR_ALL                   1 prompt, ALL               (the VRDD-2x detector)
  F2     PO_LR + A0                  2 prompts, both FILTERED    (capacity control: second model, same update set)
  F2s    PO_LR(seed s) + PO_LR(s')   2 prompts, both FILTERED, same optimizer, other seed (if the sample order matches)
  FA     PO_LR + PO_LR_ALL           2 prompts, FILTERED + ALL
Two-model detectors average the per-sample energies (LSE). Classification (ACC) of F1, A1, F2 (mean logits) and F2s.
  python -B research_integration/strong_method/diag/capacity_control.py
"""
import glob
import os

import numpy as np
from scipy.stats import wilcoxon
from sklearn.metrics import roc_auc_score

R = "E:/DOCO_SM/runs"
ST = ["places365", "textures", "inaturalist", "sun", "ssb_hard", "ninco"]
SETS = {"imagenet_c": ("E:/DOCO_PREPROCESSING/FULL_TABLE1_CLEAN/P1", ["main", "seed2", "seed3"], 15),
        "laion_c": ("E:/DOCO_PREPROCESSING/LAION_P1/P1", ["L_main", "seed2_laion", "seed3_laion"], 6)}
OUT = "research_integration/strong_method/diag/CONFLICT_DIAG"


def lse(l):
    l = l.astype(np.float64); m = l.max(1); return m + np.log(np.exp(l - m[:, None]).sum(1))


def doms(p):
    return [os.path.basename(d) for d in sorted(glob.glob(p + "/*")) if os.path.isdir(d)]


def main():
    L = ["# Capacity control: update set vs second prompt (3060, descriptive, no selection)", "",
         "Energy AUROC / ACC, seed-averaged per (stream, domain) unit, then mean over units. Two-model detectors average "
         "per-sample energies; two-model classifiers average logits. F2s = PO_LR of seed s with PO_LR of seed s+1 "
         "(cyclic), only where the sample order is identical.", ""]
    for sname, (p1, tags, nd) in SETS.items():
        U = {}  # (stream, idx) -> list over seeds of dict
        for st in ST:
            ks = doms(f"{p1}/{st}/domains")[:nd]
            for i, k in enumerate(ks):
                per = {}
                for si, tag in enumerate(tags):
                    if si == 0:
                        z = np.load(f"{p1}/{st}/domains/{k}/samples.npz", allow_pickle=True); LA0, y = z["logits"], z["labels"]
                    else:
                        z = np.load(f"{R}/{tag}/{st}/A0/{k}/outputs.npz"); LA0, y = z["logits"], z["labels"]
                    o1 = np.load(f"{R}/{tag}/{st}/PO_LR/{k}/outputs.npz"); o2 = np.load(f"{R}/{tag}/{st}/PO_LR_ALL/{k}/outputs.npz")
                    assert (o1["labels"] == y).all() and (o2["labels"] == y).all()
                    per[si] = (y, LA0.astype(np.float32), o1["logits"].astype(np.float32), o2["logits"].astype(np.float32))
                rows = []
                for si in per:
                    y, LA0, Lp, La = per[si]; kn = y >= 0
                    eA0, eP, eA = lse(LA0), lse(Lp), lse(La)
                    au = lambda e: 100 * roc_auc_score(kn, e)  # noqa: E731
                    ac = lambda l: 100 * (l.argmax(1)[kn] == y[kn]).mean()  # noqa: E731
                    r = {"F1": au(eP), "A1": au(eA), "F2": au((eP + eA0) / 2), "FA": au((eP + eA) / 2), "A0": au(eA0),
                         "acc_F1": ac(Lp), "acc_A1": ac(La), "acc_F2": ac((Lp + LA0) / 2)}
                    sj = (si + 1) % len(per); yj = per[sj][0]
                    hh = lambda a, u: 2 * a * u / (a + u)  # noqa: E731
                    r["H_V2"] = hh(r["acc_F1"], r["A1"]); r["H_F2"] = hh(r["acc_F2"], r["F2"]); r["H_V1"] = hh(r["acc_F1"], r["F1"])
                    if len(yj) == len(y) and (yj == y).all():
                        Lq = per[sj][2]
                        r["F2s"] = au((eP + lse(Lq)) / 2); r["acc_F2s"] = ac((Lp + Lq) / 2)
                        r["H_F2s"] = hh(r["acc_F2s"], r["F2s"])
                    rows.append(r)
                U[(st, i)] = rows
        keys = ["A0", "F1", "A1", "F2", "F2s", "FA", "acc_F1", "acc_A1", "acc_F2", "acc_F2s", "H_V1", "H_V2", "H_F2", "H_F2s"]
        M = {k: np.array([np.mean([r[k] for r in v]) for v in U.values() if all(k in r for r in v)]) for k in keys}
        nF2s = len(M["F2s"])
        L += [f"## {sname} ({len(U)} units; F2s available on {nF2s})", "",
              "| detector | prompts | update set | AUROC |", "|---|---|---|---|",
              f"| A0 (DOCO) | 1 | FILTERED | {M['A0'].mean():.2f} |",
              f"| F1 = PO_LR | 1 | FILTERED | {M['F1'].mean():.2f} |",
              f"| F2 = PO_LR + A0 | 2 | FILTERED + FILTERED | {M['F2'].mean():.2f} |"]
        if nF2s:
            L.append(f"| F2s = PO_LR + PO_LR(other seed) | 2 | FILTERED + FILTERED | {M['F2s'].mean():.2f} |")
        L += [f"| A1 = PO_LR_ALL | 1 | ALL | {M['A1'].mean():.2f} |",
              f"| FA = PO_LR + PO_LR_ALL | 2 | FILTERED + ALL | {M['FA'].mean():.2f} |", "",
              "| paired contrast (AUROC) | mean diff | wins | Wilcoxon p |", "|---|---|---|---|"]
        def c(a, b):
            A = np.array([np.mean([r[a] for r in v]) for v in U.values() if all(a in r and b in r for r in v)])
            B = np.array([np.mean([r[b] for r in v]) for v in U.values() if all(a in r and b in r for r in v)])
            d = A - B
            return f"| {a} - {b} | {d.mean():+.2f} | {int((d > 0).sum())}/{len(d)} | {wilcoxon(d).pvalue:.1e} |"
        L += [c("F2", "F1"), c("A1", "F1"), c("A1", "F2")]
        if nF2s:
            L += [c("F2s", "F1"), c("A1", "F2s")]
        L += [c("FA", "A1"), "", "| classifier | ACC |", "|---|---|",
              f"| F1 = PO_LR | {M['acc_F1'].mean():.2f} |", f"| F2 = PO_LR + A0 (mean logits) | {M['acc_F2'].mean():.2f} |"]
        if nF2s:
            L.append(f"| F2s = PO_LR + PO_LR(other seed) | {M['acc_F2s'].mean():.2f} |")
        L += [f"| A1 = PO_LR_ALL | {M['acc_A1'].mean():.2f} |", "",
              "Systems at equal compute (per-domain H, then mean): V1 = PO_LR pred + own energy (1x); V2 = PO_LR pred + PO_LR_ALL "
              "energy (2x, VRDD-2x); F2 = PO_LR + A0 for both pred and energy (2x); F2s = PO_LR + PO_LR(other seed) (2x).", "",
              "| paired contrast (H) | mean diff | wins | Wilcoxon p |", "|---|---|---|---|", c("H_V2", "H_V1"), c("H_V2", "H_F2")]
        if nF2s:
            L.append(c("H_V2", "H_F2s"))
        L.append("")
    open(f"{OUT}/CAPACITY_CONTROL.md", "w", encoding="utf-8").write("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
