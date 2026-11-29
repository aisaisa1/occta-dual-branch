"""d35 (CPU, descriptive, no selection): where do the known samples fail on LAION-C vs IN-C? 3060 stored logits, seeds 1-3.
Per benchmark, pooled over 6 streams x domains x 3 seeds, knowns only:
  - routing: share admitted (`used` of PO_LR) and ACC of F (K2(PO_LR)), DOCO, DINOv2, TRIADE fusion on admitted / rejected
  - true-class rank of the fusion (top-1, top-5, top-20, > 100) and of F and DINO separately
  - per corruption: ACC F / DINO / fused, admitted share, top-5 of the fusion
  - adaptation effect: F - DOCO ACC on admitted / rejected
  python -B -m research_integration.strong_method.diag.d35_laion_cls_diag > research_integration/strong_method/logs/d35_laion_cls_diag.md
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from research_integration.dual_backbone.final_system import logsm
from research_integration.strong_method.diag import final_tables_k2 as FK

RUNS = Path("E:/DOCO_SM/runs")
DROOT = Path("E:/DOCO_DB_3060/dinov2_l14_lc")
ST = ["places365", "textures", "inaturalist", "sun", "ssb_hard", "ninco"]
CORR = ["gaussian_noise", "shot_noise", "impulse_noise", "defocus_blur", "glass_blur", "motion_blur", "zoom_blur", "snow",
        "frost", "fog", "brightness", "contrast", "elastic_transform", "pixelate", "jpeg_compression"]
B = {"imagenet_c": ("E:/DOCO_PREPROCESSING/FULL_TABLE1_CLEAN/P1", {1: "main", 2: "seed2", 3: "seed3"},
                    [f"{i:02d}_{c}" for i, c in enumerate(CORR)]),
     "laion_c": ("E:/DOCO_PREPROCESSING/LAION_P1/P1", {1: "L_main", 2: "seed2_laion", 3: "seed3_laion"},
                 ["00_mosaic", "01_vertical_lines", "02_glitched", "03_luminance", "04_geometric_shapes", "05_sticker"])}


def rank(lp, y):
    return (lp > lp[np.arange(len(y)), y][:, None]).sum(1)   # 0 = top-1


def main():
    P = print
    P("# d35 Known-sample failure anatomy, LAION-C vs IN-C (3060, seeds 1-3, descriptive)\n")
    P("F = K2(PO_LR), DOCO = DOCO+P1 (seed 1 P1 cache, seeds 2-3 A0), D = DINOv2-L lc, fused = (logsm F + logsm D)/2 (TRIADE/PACE "
      "class). Admitted = PO_LR native routing `used`.\n")
    for bench, (p1, tags, keys) in B.items():
        rows = {k: [] for k in keys}
        for st in ST:
            for sd in (1, 2, 3):
                k2 = FK.K2()
                for k in keys:
                    zl = np.load(RUNS / tags[sd] / st / "PO_LR" / k / "outputs.npz")
                    z0 = np.load(f"{p1}/{st}/domains/{k}/samples.npz") if sd == 1 else \
                        np.load(RUNS / tags[sd] / st / "A0" / k / "outputs.npz")
                    dz = np.load(DROOT / bench / st / f"{k}.npz")
                    y = zl["labels"]; assert np.array_equal(dz["labels"], y) and np.array_equal(z0["labels"], y)
                    F = k2(zl["logits"]); kn = y >= 0; yk = y[kn]
                    lf, ld = logsm(F)[kn], logsm(dz["logits"])[kn]; lu = (lf + ld) / 2
                    l0 = z0["logits"][kn].astype(np.float64)
                    rows[k].append(np.c_[zl["used"][kn], lf.argmax(1) == yk, l0.argmax(1) == yk, ld.argmax(1) == yk,
                                         lu.argmax(1) == yk, rank(lu, yk), rank(lf, yk), rank(ld, yk)])
            print(f"{bench} {st} done", file=sys.stderr, flush=True)
        X = np.concatenate([np.concatenate(v) for v in rows.values()]).astype(float)
        adm = X[:, 0] == 1
        P(f"## {bench} ({len(X):,} known predictions)\n")
        P("| subset | share | ACC F | ACC DOCO | ACC DINO | ACC fused | F - DOCO | fused top-5 |")
        P("|---|---|---|---|---|---|---|---|")
        for nm, m in (("all", np.ones(len(X), bool)), ("admitted", adm), ("rejected", ~adm)):
            x = X[m]
            P(f"| {nm} | {100 * m.mean():.1f}% | {100 * x[:, 1].mean():.2f} | {100 * x[:, 2].mean():.2f} | {100 * x[:, 3].mean():.2f} | "
              f"{100 * x[:, 4].mean():.2f} | {100 * (x[:, 1] - x[:, 2]).mean():+.2f} | {100 * (x[:, 5] < 5).mean():.2f} |")
        P("\nTrue-class rank (share of knowns):\n")
        P("| model | top-1 | top-5 | top-20 | rank > 100 | median rank |"); P("|---|---|---|---|---|---|")
        for nm, c in (("fused", 5), ("F", 6), ("DINO", 7)):
            r = X[:, c]
            P(f"| {nm} | {100 * (r < 1).mean():.2f} | {100 * (r < 5).mean():.2f} | {100 * (r < 20).mean():.2f} | "
              f"{100 * (r >= 100).mean():.2f} | {np.median(r):.0f} |")
        P("\nBoth wrong (F and DINO): share of knowns " f"{100 * ((X[:, 1] == 0) & (X[:, 3] == 0)).mean():.2f}%, of which fused "
          f"top-5 {100 * (X[(X[:, 1] == 0) & (X[:, 3] == 0), 5] < 5).mean():.2f}%\n")
        P("Per domain:\n")
        P("| domain | admitted | ACC F | ACC DOCO | ACC DINO | ACC fused | fused top-5 | median rank fused |")
        P("|---|---|---|---|---|---|---|---|")
        for k, v in rows.items():
            x = np.concatenate(v).astype(float)
            P(f"| {k} | {100 * x[:, 0].mean():.1f}% | {100 * x[:, 1].mean():.2f} | {100 * x[:, 2].mean():.2f} | {100 * x[:, 3].mean():.2f} | "
              f"{100 * x[:, 4].mean():.2f} | {100 * (x[:, 5] < 5).mean():.2f} | {np.median(x[:, 5]):.0f} |")
        P("")


if __name__ == "__main__":
    main()
