"""d26d (EXPLORATORY on Places365 dev; candidate fixed BEFORE reading the source subset): magnitude vs the unadapted model.
Uses d26a source (= DOCO's raw/unprompted path) logits on the subset (batches 0,10,..,150 of every domain, 1024/domain).
Read-outs:
  Q1 source norm AUROC (is ||f|| informative before adaptation?)
  Q2 per-image norm ratio arm/source, knowns vs unknowns (does FILTERED inflate unknown norms? does ALL shrink them?)
  Q3 candidate RAWMAG (one config, no tuning): z'' = ||f_raw|| * normalize(f_adapted) W^T + b, score = energy(z'');
     compared with energy of FILTERED, ALL and source on the same subset. Prediction is untouched (argmax of the arm).
     A single-branch detector with raw-path magnitude would remove the need for the ALL branch if RAWMAG(FILTERED) >= ALL.
If promising, RAWMAG is frozen as is and tested on held-out streams (Textures, iNat, SUN, NINCO, SSB-Hard) before any claim.
"""
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score
import importlib.util

R = Path(__file__).resolve().parents[3]
spec = importlib.util.spec_from_file_location("m26", R / "research_integration/strong_method/diag/d26_mechanism.py")
M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)


def feats(z):
    f = (z - M.B) @ M.PINV.T; n = np.linalg.norm(f, axis=1); return f / n[:, None], n


def auc(s, kn):
    return 100 * roc_auc_score(kn.astype(int), s)


def main():
    src = np.load(R / "research_integration/strong_method/logs/d26_source_logits.npz"); idx = src["idx"]
    rows = {a: [] for a in M.ARMS}; srow = []
    for d in M.D:
        y = np.load(M.P1 / d / "samples.npz")["labels"][idx]; kn = y >= 0
        zs = src[d].astype(np.float64); fs, ns = feats(zs)
        srow.append({"auroc_energy": auc(M.lse(zs), kn), "auroc_norm": auc(ns, kn), "acc": 100 * float((zs[kn].argmax(1) == y[kn]).mean()),
                     "norm_k": float(ns[kn].mean()), "norm_u": float(ns[~kn].mean())})
        for a in M.ARMS:
            z, _ = M.load(a, d); z = z[idx]; fa, na = feats(z)
            rawmag = M.lse(ns[:, None] * fa @ M.W.T + M.B)
            r = na / ns
            rows[a].append({"auroc_energy": auc(M.lse(z), kn), "auroc_rawmag": auc(rawmag, kn), "auroc_norm": auc(na, kn),
                            "ratio_k": float(np.median(r[kn])), "ratio_u": float(np.median(r[~kn])),
                            "acc": 100 * float((z[kn].argmax(1) == y[kn]).mean())})
    mean = lambda L: {k: float(np.mean([x[k] for x in L])) for k in L[0]}
    out = {"source": mean(srow), "arms": {a: mean(v) for a, v in rows.items()},
           "per_domain_rawmag": {a: [x["auroc_rawmag"] for x in v] for a, v in rows.items()},
           "per_domain_energy": {a: [x["auroc_energy"] for x in v] for a, v in rows.items()}}
    (R / "research_integration/strong_method/logs/d26_rawmag.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("source", "arms")}, indent=1))


if __name__ == "__main__":
    main()
