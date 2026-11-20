"""Dual-backbone stage 0 analysis (CPU), decision per PROTOCOL_DB0.md.

Inputs: stage-0 logits ($DB0_OUT), the 5080 P1 cache (DOCO seed 1), and 5080 VRDD seed-1 runs (PO_LR, PO_LR_ALL) for the
streams where they exist. Labels only for evaluation.
  python -B -m research_integration.dual_backbone.stage0_analyze --streams places365 ssb_hard
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score
from scipy.stats import rankdata

OUT = Path(os.environ.get("DB0_OUT", "/media/aisya/Data/DOCO_5080/DB0"))
P1 = Path(os.environ.get("VRDD_P1_ROOT", "/media/aisya/Data/DOCO_5080/P1CACHE/P1"))
RUNS = Path(os.environ.get("VRDD_WORK_ROOT", "/media/aisya/Data/DOCO_5080/work")) / "DOCO_SM/runs/main"
CORR = ["gaussian_noise", "shot_noise", "impulse_noise", "defocus_blur", "glass_blur", "motion_blur", "zoom_blur", "snow",
        "frost", "fog", "brightness", "contrast", "elastic_transform", "pixelate", "jpeg_compression"]
CLS = ["vitb16_augreg2", "vitl16_augreg", "vitl14_clip", "convnextl_in22k", "dinov2_b14_lc", "dinov2_l14_lc"]
DET = ["dinov2_b14_lc", "dinov2_l14_lc", "vitl14_clip", "vitl16_augreg"]


def sm(l):
    l = l.astype(np.float64); l = l - l.max(1, keepdims=True); p = np.exp(l); return p / p.sum(1, keepdims=True)


def lse(l):
    l = l.astype(np.float64); m = l.max(1); return m + np.log(np.exp(l - m[:, None]).sum(1))


def load(p):
    z = np.load(p); return z["logits"], z["labels"]


def analyze(st):
    rows = []
    have_vrdd = (RUNS / st / "PO_LR").is_dir() and (RUNS / st / "PO_LR_ALL").is_dir()
    have_p1 = (P1 / st / "domains").is_dir()
    for i, c in enumerate(CORR):
        k = f"{i:02d}_{c}"
        r = {"domain": k}
        y = None
        logits = {}
        for m in CLS:
            f = OUT / m / st / f"{k}.npz"
            if f.is_file():
                logits[m], y = load(f)
        if y is None:
            continue
        kn = y >= 0
        for m, L in logits.items():
            pr = L.argmax(1)
            r[f"acc_{m}"] = float((pr[kn] == y[kn]).mean())
            r[f"auc_{m}"] = float(roc_auc_score(kn, lse(L)))
        if have_p1:
            z = np.load(P1 / st / "domains" / k / "samples.npz"); L0 = z["logits"]
            r["acc_DOCO"] = float((L0.argmax(1)[kn] == y[kn]).mean()); r["auc_DOCO"] = float(roc_auc_score(kn, lse(L0)))
        if have_vrdd:
            Lp = np.load(RUNS / st / "PO_LR" / k / "outputs.npz")["logits"]; La = np.load(RUNS / st / "PO_LR_ALL" / k / "outputs.npz")["logits"]
            ev = lse(La); pp = Lp.argmax(1); errv = pp[kn] != y[kn]
            r["acc_VRDD"] = float((~errv).mean()); r["auc_VRDD"] = float(roc_auc_score(kn, ev))
            Pv = sm(Lp)
            for m, L in logits.items():
                pm = L.argmax(1); errm = pm[kn] != y[kn]
                r[f"rho_{m}"] = float(np.corrcoef(errv.astype(float), errm.astype(float))[0, 1])
                r[f"ensacc_{m}"] = float(((Pv + sm(L)) / 2).argmax(1)[kn].__eq__(y[kn]).mean())
            for m in DET:
                if m in logits:
                    fused = rankdata(ev) + rankdata(lse(logits[m]))
                    r[f"fuseauc_{m}"] = float(roc_auc_score(kn, fused))
        rows.append(r)
    keys = sorted({k for r in rows for k in r if k != "domain"})
    mean = {k: 100 * float(np.mean([r[k] for r in rows if k in r])) if not k.startswith("rho") else float(np.mean([r[k] for r in rows if k in r])) for k in keys}
    return {"stream": st, "domains": len(rows), "have_vrdd": have_vrdd, "have_p1": have_p1, "mean": mean, "rows": rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--streams", nargs="+", default=["places365", "ssb_hard"])
    a = ap.parse_args()
    res = {st: analyze(st) for st in a.streams}
    for st, v in res.items():
        m = v["mean"]
        print(f"\n== {st} (domains {v['domains']}, VRDD {v['have_vrdd']}) ==")
        for x in ("DOCO", "VRDD"):
            if f"acc_{x}" in m:
                print(f"  {x:16s} ACC {m[f'acc_{x}']:6.2f}  AUROC {m[f'auc_{x}']:6.2f}")
        for x in CLS:
            if f"acc_{x}" in m:
                extra = f"  rho {m.get(f'rho_{x}', float('nan')):.3f}  ens-ACC {m.get(f'ensacc_{x}', float('nan')):6.2f}" if f"rho_{x}" in m else ""
                fu = f"  fused-AUROC {m[f'fuseauc_{x}']:6.2f}" if f"fuseauc_{x}" in m else ""
                print(f"  {x:16s} src ACC {m[f'acc_{x}']:6.2f}  AUROC {m[f'auc_{x}']:6.2f}{extra}{fu}")
    (OUT / "STAGE0_RESULTS.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
