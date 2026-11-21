"""DB1-DEV analysis A/B (CPU, information only; PROTOCOL_DB1_DEV.md Amendment D1). Labels only for evaluation.

A. 2x2 correctness of the adapting branch (VRDD PO_LR or DOCO P1) vs the frozen candidate on known samples, accuracy of
   the LOGP fusion inside each cell, and the oracle-selection ceiling (correct if either branch is correct).
B. On disagreement samples (exactly one branch correct): AUROC of label-free signals for "candidate is the correct one".
   Detection: per-branch causal z-scored energy (as ZRUN); mean z of knowns and unknowns per branch, and how often the
   candidate pushes an unknown towards "known" (z_cand > z_base) or a known towards "unknown" (z_cand < z_base).
C. Fixed-weight controls: LOGP with w_base in {0.25, 0.5, 0.75}; ZRUN with w_base in {1/3, 1/2, 2/3}; dev H grid.
  python -B -m research_integration.dual_backbone.db1_ab_complementarity --streams places365 ssb_hard
"""
from __future__ import annotations

import argparse
import json

import numpy as np
from sklearn.metrics import roc_auc_score

from research_integration.dual_backbone.db1_e1_fusion import CORR, OUT, P1, RUNS, RunningZ, ent, h, logsm, lse

W_CLS = (0.25, 0.5, 0.75)
W_DET = (1 / 3, 1 / 2, 2 / 3)


def load(stream, base, cand, k):
    zc = np.load(OUT / cand / stream / f"{k}.npz")
    Lc, y = zc["logits"], zc["labels"]
    z1 = np.load(P1 / stream / "domains" / k / "samples.npz")
    assert np.array_equal(z1["labels"], y)
    if base == "DOCO":
        return z1["logits"], z1["logits"], Lc, y
    o1 = np.load(RUNS / stream / "PO_LR" / k / "outputs.npz")
    o2 = np.load(RUNS / stream / "PO_LR_ALL" / k / "outputs.npz")
    assert np.array_equal(o1["labels"], y) and np.array_equal(o2["labels"], y)
    return o1["logits"], o2["logits"], Lc, y


def auc(y, s):
    return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else float("nan")


def analyze(stream, base, cand):
    zb, zc = RunningZ(), RunningZ()
    cells = np.zeros(4)
    fuse_ok = np.zeros(4)
    sig = {"dmaxp": [], "dnegent": [], "dmargin": [], "dz": []}
    pick = []
    det = {"zb_known": [], "zb_unk": [], "zc_known": [], "zc_unk": [], "unk_pushed_known": [], "known_pushed_unk": []}
    hgrid = {(wc, wd): [] for wc in W_CLS for wd in W_DET}
    for i, c in enumerate(CORR):
        k = f"{i:02d}_{c}"
        Lb, Ld, Lc, y = load(stream, base, cand, k)
        kn = y >= 0
        lpb, lpc = logsm(Lb), logsm(Lc)
        sb, sc = zb(lse(Ld)), zc(lse(Lc))
        pb, pc = lpb.argmax(1), lpc.argmax(1)
        okb, okc = (pb == y), (pc == y)
        fused = ((lpb + lpc) / 2).argmax(1) == y
        cell = np.where(okb & okc, 0, np.where(~okb & okc, 1, np.where(okb & ~okc, 2, 3)))
        for j in range(4):
            m = kn & (cell == j)
            cells[j] += m.sum()
            fuse_ok[j] += (fused & m).sum()
        dis = kn & (okb ^ okc)
        top2b, top2c = np.sort(lpb, 1)[:, -2:], np.sort(lpc, 1)[:, -2:]
        sig["dmaxp"].append(np.exp(top2c[:, 1]) - np.exp(top2b[:, 1]))
        sig["dnegent"].append(ent(lpb) - ent(lpc))
        sig["dmargin"].append((top2c[:, 1] - top2c[:, 0]) - (top2b[:, 1] - top2b[:, 0]))
        sig["dz"].append(sc - sb)
        pick.append(np.where(dis, okc.astype(int), -1))
        det["zb_known"].append(sb[kn]); det["zb_unk"].append(sb[~kn])
        det["zc_known"].append(sc[kn]); det["zc_unk"].append(sc[~kn])
        det["unk_pushed_known"].append(float((sc[~kn] > sb[~kn]).mean()))
        det["known_pushed_unk"].append(float((sc[kn] < sb[kn]).mean()))
        for wc in W_CLS:
            a = float((((wc * lpb + (1 - wc) * lpc)).argmax(1)[kn] == y[kn]).mean())
            for wd in W_DET:
                u = auc(kn.astype(int), wd * sb + (1 - wd) * sc)
                hgrid[(wc, wd)].append(h(a, u))
    pick = np.concatenate(pick)
    m = pick >= 0
    sig_auc = {s: auc(pick[m], np.concatenate(v)[m]) for s, v in sig.items()}
    n = cells.sum()
    res = {
        "stream": stream, "base": base, "cand": cand,
        "cells_frac": {"both_ok": cells[0] / n, "base_wrong_cand_ok": cells[1] / n, "base_ok_cand_wrong": cells[2] / n, "both_wrong": cells[3] / n},
        "fusion_acc_in_cell": {"both_ok": fuse_ok[0] / max(cells[0], 1), "base_wrong_cand_ok": fuse_ok[1] / max(cells[1], 1),
                               "base_ok_cand_wrong": fuse_ok[2] / max(cells[2], 1), "both_wrong": fuse_ok[3] / max(cells[3], 1)},
        "oracle_acc": 1 - cells[3] / n,
        "disagreement_frac": (cells[1] + cells[2]) / n,
        "signal_auroc_pick_cand": sig_auc,
        "det": {"mean_z_base_known": float(np.concatenate(det["zb_known"]).mean()), "mean_z_base_unk": float(np.concatenate(det["zb_unk"]).mean()),
                "mean_z_cand_known": float(np.concatenate(det["zc_known"]).mean()), "mean_z_cand_unk": float(np.concatenate(det["zc_unk"]).mean()),
                "unk_pushed_known": float(np.mean(det["unk_pushed_known"])), "known_pushed_unk": float(np.mean(det["known_pushed_unk"]))},
        "H_fixed": {f"wc{wc}_wd{wd:.3f}": 100 * float(np.mean(v)) for (wc, wd), v in hgrid.items()},
    }
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--streams", nargs="+", default=["places365", "ssb_hard"])
    ap.add_argument("--cand", default="dinov2_l14_lc")
    a = ap.parse_args()
    res = [analyze(st, base, a.cand) for base in ("VRDD", "DOCO") for st in a.streams]
    for r in res:
        print(f"\n=== {r['base']} + {r['cand']} | {r['stream']}")
        cf, fa = r["cells_frac"], r["fusion_acc_in_cell"]
        print("  A. known samples: " + ", ".join(f"{key} {100 * v:.2f}% (fusion ok {100 * fa[key]:.1f}%)" for key, v in cf.items()))
        print(f"     oracle-selection ACC {100 * r['oracle_acc']:.2f}, disagreement {100 * r['disagreement_frac']:.2f}%")
        print("  B. AUROC of signal for 'candidate is the correct branch' (disagreements): "
              + ", ".join(f"{s} {v:.3f}" for s, v in r["signal_auroc_pick_cand"].items()))
        d = r["det"]
        print(f"     z known/unknown: base {d['mean_z_base_known']:+.2f}/{d['mean_z_base_unk']:+.2f}, cand {d['mean_z_cand_known']:+.2f}/{d['mean_z_cand_unk']:+.2f};"
              f" unknown pushed to known by cand {100 * d['unk_pushed_known']:.1f}%, known pushed to unknown {100 * d['known_pushed_unk']:.1f}%")
    print("\n  C. fixed-weight dev H (mean of streams), rows w_cls(base), cols w_det(base) 1/3, 1/2, 2/3")
    for base in ("VRDD", "DOCO"):
        bs = [r for r in res if r["base"] == base]
        for wc in W_CLS:
            vals = [np.mean([r["H_fixed"][f"wc{wc}_wd{wd:.3f}"] for r in bs]) for wd in W_DET]
            print(f"  {base:4s} wc {wc:.2f}: " + "  ".join(f"{v:6.2f}" for v in vals))
    (OUT / "DB1_AB_RESULTS.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
