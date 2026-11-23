"""d26c (EXPLORATORY, written after reading d26b): is the ALL-vs-FILTERED AUROC gain a feature-MAGNITUDE effect?
d26b showed unknown CLS norms drop under ALL (PO_LR 33.4 -> 25.4) while known norms and direction-only (max-cosine) AUROC
barely move. Checks per arm (energy score, Places365 seed 1, 15 domains):
  auroc_energy        : energy of the stored logits
  auroc_norm          : ||f|| alone as known-score
  auroc_energy_unit   : energy after removing magnitude: z' = S * normalize(f) W^T + b, S = 31.5 (global mean ||f||)
  auroc_maxcos        : direction only
If the FILTERED->ALL gain survives in auroc_energy_unit, it is directional; if it vanishes, it is magnitude.
Also the per-image norm change ALL/FILTERED for knowns vs unknowns.
"""
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

import importlib.util
R = Path(__file__).resolve().parents[3]
spec = importlib.util.spec_from_file_location("m26", R / "research_integration/strong_method/diag/d26_mechanism.py")
M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
S = 31.5


def auc(s, kn):
    return 100 * roc_auc_score(kn.astype(int), s)


def main():
    out = {a: {"auroc_energy": [], "auroc_norm": [], "auroc_energy_unit": [], "auroc_maxcos": []} for a in M.ARMS}
    ratio = {p: {"known": [], "unknown": []} for p in ("A0|A0_ALL", "PO_LR|PO_LR_ALL")}
    for d in M.D:
        y = np.load(M.P1 / d / "samples.npz")["labels"]; kn = y >= 0
        F = {}
        for a in M.ARMS:
            z, _ = M.load(a, d)
            f = (z - M.B) @ M.PINV.T; nrm = np.linalg.norm(f, axis=1); fn = f / nrm[:, None]
            F[a] = nrm
            out[a]["auroc_energy"].append(auc(M.lse(z), kn)); out[a]["auroc_norm"].append(auc(nrm, kn))
            out[a]["auroc_energy_unit"].append(auc(M.lse(S * fn @ M.W.T + M.B), kn))
            out[a]["auroc_maxcos"].append(auc((fn @ M.WN.T).max(1), kn))
        for p in ratio:
            f_, a_ = p.split("|"); r = F[a_] / F[f_]
            ratio[p]["known"].append(float(np.median(r[kn]))); ratio[p]["unknown"].append(float(np.median(r[~kn])))
    res = {"arms": {a: {k: float(np.mean(v)) for k, v in m.items()} for a, m in out.items()},
           "norm_ratio_ALL_over_FILTERED_median": {p: {k: float(np.mean(v)) for k, v in r.items()} for p, r in ratio.items()},
           "per_domain": out}
    for f_, a_ in (("A0", "A0_ALL"), ("PO_LR", "PO_LR_ALL")):
        res[f"gain_{a_}"] = {k: res["arms"][a_][k] - res["arms"][f_][k] for k in out[f_]}
    (R / "research_integration/strong_method/logs/d26_magnitude.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "per_domain"}, indent=1))


if __name__ == "__main__":
    main()
