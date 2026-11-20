"""Paired DOCO vs VRDD-K1 on one stream and seed (same definitions as strong_method/diag/d19_heldout_3seed.py). CPU only.

DOCO seed 1 = P1 cache samples.npz logits; seeds >1 = harness A0 outputs. VRDD-K1 = <cls-arm> prediction (default
PO_LR; PO_LR_EG for SM10) + <det-arm> energy (default PO_LR_ALL).
DOCO AUROC with entropy (official, as d19) and with energy (reported).

  python -B -m research_integration.port_5080.paired --p1-root <P1> --runs-root <runs> --stream places365 --seed 1 --tag main
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score


def sm(l):
    l = l - l.max(1, keepdims=True); p = np.exp(l); return p / p.sum(1, keepdims=True)


def lse(l):
    m = l.max(1); return m + np.log(np.exp(l - m[:, None]).sum(1))


def ne(l):
    p = sm(l); return (p * np.log(p + 1e-12)).sum(1)


def H(a, u):
    return 2 * a * u / (a + u)


def paired(p1_root, runs_root, stream, seed, tag, cls_arm="PO_LR", det_arm="PO_LR_ALL"):
    P1 = Path(p1_root) / stream / "domains"
    R = Path(runs_root) / tag / stream
    rows = []
    for d in sorted(p.name for p in P1.iterdir() if p.is_dir()):
        z = np.load(P1 / d / "samples.npz"); y = z["labels"]; k = y >= 0
        L0 = z["logits"].astype(np.float32) if seed == 1 else np.load(R / "A0" / d / "outputs.npz")["logits"].astype(np.float32)
        Lp = np.load(R / cls_arm / d / "outputs.npz")["logits"].astype(np.float32)
        La = np.load(R / det_arm / d / "outputs.npz")["logits"].astype(np.float32)
        a0 = (L0.argmax(1)[k] == y[k]).mean(); u0 = roc_auc_score(k, ne(L0)); u0e = roc_auc_score(k, lse(L0))
        a1 = (Lp.argmax(1)[k] == y[k]).mean(); u1 = roc_auc_score(k, lse(La))
        rows.append([a0, u0, H(a0, u0), u0e, H(a0, u0e), a1, u1, H(a1, u1)])
    m = 100 * np.array(rows).mean(0)
    return {"stream": stream, "seed": seed, "domains": len(rows), "cls_arm": cls_arm, "det_arm": det_arm,
            "DOCO_entropy": m[[0, 1, 2]].tolist(), "DOCO_energy": m[[0, 3, 4]].tolist(), "VRDD_K1": m[[5, 6, 7]].tolist(),
            "d_vs_DOCO_entropy": (m[[5, 6, 7]] - m[[0, 1, 2]]).tolist(), "d_vs_DOCO_energy": (m[[5, 6, 7]] - m[[0, 3, 4]]).tolist()}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--p1-root", required=True); ap.add_argument("--runs-root", required=True)
    ap.add_argument("--stream", default="places365"); ap.add_argument("--seed", type=int, default=1); ap.add_argument("--tag", default="main")
    ap.add_argument("--cls-arm", default="PO_LR", help="classification path arm, e.g. PO_LR_EG (PROTOCOL_SM10)")
    ap.add_argument("--det-arm", default="PO_LR_ALL")
    ap.add_argument("--out")
    a = ap.parse_args()
    r = paired(a.p1_root, a.runs_root, a.stream, a.seed, a.tag, a.cls_arm, a.det_arm)
    print(json.dumps(r, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps(r, indent=1), encoding="utf-8")
    sys.exit(0)
