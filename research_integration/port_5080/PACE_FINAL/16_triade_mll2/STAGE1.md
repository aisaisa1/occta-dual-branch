# SM13 / TRIADE-MLL2, stage 1 (A13): **BLOCKED** (G3 implementation defect, see below); stage 2 not started

**Why BLOCKED.** G1 (0.0) and G2 (0.0) pass. G3 failed only because `sm13_analyze.py` also compared the per-sample `used` arrays across arms. `used` is the per-batch admission mask written by the harness (`run_sm12.py:477-509`), which legitimately differs between arms (PO_LR_ALL 9984/9984; PO_LR 4334-5395; PO_LR_MLL2 4422-5204 per domain). The protocol's G3 asks for identical labels and sample order only; labels of PO_LR, PO_LR_MLL2, PO_LR_ALL and the DINOv2 cache are identical in every domain (the stored outputs carry no sample ids). The defect is in our gate code, not in the data. It was not corrected after the numbers below had been printed: **perlu keputusan**. Per A13 (BLOCKED → stop) stage 2 was not started.

The numbers below were computed by the same run; under the protocol they are **not a verdict** ("any failure → BLOCKED, no verdict read").

Gates: G1 (T == tables_part2 'TRIADE+DINOv2+K2', per domain) max |Δ| 0.0e+00; G2 (PACE-MLL2 == sm12_analyze MLL2 PACE row) max |Δ| 0.0e+00; G3 (labels and used masks identical) False → **FAIL**

| domain | T ACC | T-M1 ACC | T AUROC | T-M1 AUROC | T H | T-M1 H | ΔH |
|---|---|---|---|---|---|---|---|
| 00_gaussian_noise | 63.36 | 63.56 | 81.14 | 81.14 | 71.16 | 71.28 | +0.13 |
| 01_shot_noise | 65.95 | 66.07 | 82.21 | 82.21 | 73.19 | 73.26 | +0.07 |
| 02_impulse_noise | 67.79 | 67.81 | 83.28 | 83.28 | 74.74 | 74.75 | +0.01 |
| 03_defocus_blur | 63.86 | 64.02 | 86.79 | 86.79 | 73.58 | 73.69 | +0.11 |
| 04_glass_blur | 54.27 | 55.85 | 83.73 | 83.73 | 65.85 | 67.01 | +1.15 |
| 05_motion_blur | 68.63 | 69.55 | 87.32 | 87.32 | 76.86 | 77.43 | +0.57 |
| 06_zoom_blur | 66.73 | 67.31 | 85.78 | 85.78 | 75.06 | 75.43 | +0.37 |
| 07_snow | 77.40 | 77.26 | 89.30 | 89.30 | 82.93 | 82.85 | -0.08 |
| 08_frost | 73.18 | 74.58 | 88.26 | 88.26 | 80.01 | 80.85 | +0.83 |
| 09_fog | 77.12 | 77.72 | 88.63 | 88.63 | 82.48 | 82.82 | +0.34 |
| 10_brightness | 83.89 | 84.13 | 92.25 | 92.25 | 87.87 | 88.00 | +0.13 |
| 11_contrast | 74.96 | 75.16 | 89.78 | 89.78 | 81.70 | 81.82 | +0.12 |
| 12_elastic_transform | 62.94 | 65.79 | 83.34 | 83.34 | 71.72 | 73.53 | +1.81 |
| 13_pixelate | 79.63 | 79.83 | 89.85 | 89.85 | 84.43 | 84.54 | +0.11 |
| 14_jpeg_compression | 79.05 | 78.67 | 89.54 | 89.54 | 83.97 | 83.75 | -0.22 |
| **mean** | 70.58 | 71.15 | 86.75 | 86.75 | 77.70 | 78.07 | **+0.36** |

Descriptive: PACE-MLL2 ACC 71.15, AUROC 86.03, H 77.77 (T-M1 ACC equals PACE-MLL2 ACC by construction).

Rule (frozen): GO iff (a) mean ΔH ≥ +0.30, (b) ΔH > 0 in ≥ 10/15 domains, (c) no domain ΔH < −1.00.

(a) +0.364 · (b) 13/15 · (c) min -0.22 → **BLOCKED**
