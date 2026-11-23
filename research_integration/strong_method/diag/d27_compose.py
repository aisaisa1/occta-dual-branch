"""d27 (CPU, exploratory, Places365 seed 1, 15 domains): oracle composition of feature MAGNITUDE and DIRECTION across arms.
For paired arms F (FILTERED) and A (ALL) on the same images: f = r_X * u_Y with r = ||f||, u = f/||f|| (exact CLS via
pinv(W)); logits = f W^T + b. Cells: (r_F,u_F)=F, (r_A,u_A)=A, (r_A,u_F) = ideal component decoupling (magnitude from ALL,
direction from FILTERED), (r_F,u_A) = reverse. Read-outs: ACC (argmax), AUROC (energy).
Plus direction drift between F and A: mean cos(u_F, u_A) on knowns/unknowns and prediction agreement on knowns.
If (r_A,u_F) does not reach ACC ~ F and AUROC ~ A, a direction-preserving norm term cannot deliver both even in principle.
"""
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score
import importlib.util

R = Path(__file__).resolve().parents[3]
spec = importlib.util.spec_from_file_location("m26", R / "research_integration/strong_method/diag/d26_mechanism.py")
M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)


def ru(z):
    f = (z - M.B) @ M.PINV.T; r = np.linalg.norm(f, axis=1); return r, f / r[:, None]


def main():
    out = {}
    for F_, A_ in M.PAIRS:
        cells = {c: {"acc": [], "auroc": []} for c in ("rF_uF", "rA_uA", "rA_uF", "rF_uA")}
        drift = {"cos_k": [], "cos_u": [], "pred_agree_k": []}
        for d in M.D:
            y = np.load(M.P1 / d / "samples.npz")["labels"]; kn = y >= 0
            rF, uF = ru(M.load(F_, d)[0]); rA, uA = ru(M.load(A_, d)[0])
            for c, (r, u) in {"rF_uF": (rF, uF), "rA_uA": (rA, uA), "rA_uF": (rA, uF), "rF_uA": (rF, uA)}.items():
                z = (r[:, None] * u) @ M.W.T + M.B
                cells[c]["acc"].append(100 * float((z[kn].argmax(1) == y[kn]).mean()))
                cells[c]["auroc"].append(100 * roc_auc_score(kn.astype(int), M.lse(z)))
            cs = (uF * uA).sum(1)
            drift["cos_k"].append(float(cs[kn].mean())); drift["cos_u"].append(float(cs[~kn].mean()))
            zF = (rF[:, None] * uF) @ M.W.T + M.B; zA = (rA[:, None] * uA) @ M.W.T + M.B
            drift["pred_agree_k"].append(100 * float((zF[kn].argmax(1) == zA[kn].argmax(1)).mean()))
        out[f"{F_}|{A_}"] = {"cells": {c: {k: float(np.mean(v)) for k, v in m.items()} for c, m in cells.items()},
                             "drift": {k: float(np.mean(v)) for k, v in drift.items()},
                             "per_domain_rA_uF_minus_F_acc": [a - b for a, b in zip(cells["rA_uF"]["acc"], cells["rF_uF"]["acc"])],
                             "per_domain_rA_uF_minus_A_auroc": [a - b for a, b in zip(cells["rA_uF"]["auroc"], cells["rA_uA"]["auroc"])]}
    (R / "research_integration/strong_method/logs/d27_compose.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: {"cells": v["cells"], "drift": v["drift"]} for k, v in out.items()}, indent=1))


if __name__ == "__main__":
    main()
