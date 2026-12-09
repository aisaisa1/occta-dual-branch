# DSA stage 0 (PILOT_DSA0.md), RTX 3060 IN-C stored logits, seeds 1-3, r 0.50 (identification only)

## Q0. Spectrum of neighbour directions (5 NN per class, 5000 unit vectors)

| top m | 16 | 32 | 64 | 128 |
|---|---|---|---|---|
| energy share | 0.063 | 0.118 | 0.218 | 0.390 |

Dimension share of m = 32: 0.042. Cosines of principal angles S32 vs WPC32: max 0.818, mean 0.326.

## Q1. Damage location (seed 1, knowns, PO_LR after K2 vs clean source feature of the same image)

| Corruption | share of ||d||^2 in S32 | var ratio in S32 | var ratio outside | ACC loss vs clean (pp) |
|---|---|---|---|---|
| 00_gaussian_noise | 0.055 | 1.258 | 0.981 | 22.82 |
| 01_shot_noise | 0.054 | 1.229 | 1.016 | 20.27 |
| 02_impulse_noise | 0.054 | 1.247 | 1.045 | 19.90 |
| 03_defocus_blur | 0.052 | 1.371 | 1.128 | 26.80 |
| 04_glass_blur | 0.052 | 1.373 | 1.105 | 29.28 |
| 05_motion_blur | 0.051 | 1.298 | 1.089 | 22.80 |
| 06_zoom_blur | 0.052 | 1.338 | 1.099 | 23.51 |
| 07_snow | 0.054 | 1.184 | 1.055 | 14.63 |
| 08_frost | 0.054 | 1.143 | 1.011 | 13.41 |
| 09_fog | 0.054 | 1.053 | 0.987 | 10.18 |
| 10_brightness | 0.055 | 0.959 | 0.968 | 3.66 |
| 11_contrast | 0.054 | 1.140 | 1.006 | 16.57 |
| 12_elastic_transform | 0.052 | 1.258 | 1.060 | 20.65 |
| 13_pixelate | 0.052 | 1.120 | 1.033 | 10.97 |
| 14_jpeg_compression | 0.054 | 1.100 | 1.024 | 10.57 |

Spearman (ratio in S / ratio outside) vs ACC loss over 15 corruptions: rho +0.943 (p 0.000).

## Q2. Oracle ceiling (unit = stream x domain, seed mean, 90 units)

### TK (ViT class branch only)

| Arm | ACC | dACC vs base | wins | Wilcoxon p | dH (T AUROC) |
|---|---|---|---|---|---|
| base | 66.49 | +0.00 | 0/90 | 1.0e+00 | +0.00 |
| O-DSA32 | 66.49 | +0.00 | 44/90 | 9.2e-01 | +0.00 |
| O-DSA16 | 66.49 | -0.00 | 44/90 | 6.8e-01 | -0.00 |
| O-DSA64 | 66.51 | +0.02 | 53/90 | 1.9e-02 | +0.01 |
| O-DIAG32 | 66.49 | -0.00 | 43/90 | 9.5e-01 | -0.00 |
| O-RND32 | 66.50 | +0.01 | 60/90 | 3.1e-04 | +0.01 |
| O-WPC32 | 66.54 | +0.04 | 58/90 | 1.7e-04 | +0.03 |
| O-FULL | 67.94 | +1.45 | 90/90 | 1.7e-16 | +0.94 |
| MIX-DSA32 | 66.49 | -0.00 | 42/90 | 4.3e-01 | -0.00 |

### T (TRIADE class (V + DINOv2))

| Arm | ACC | dACC vs base | wins | Wilcoxon p | dH (T AUROC) |
|---|---|---|---|---|---|
| base | 71.10 | +0.00 | 0/90 | 1.0e+00 | +0.00 |
| O-DSA32 | 71.10 | +0.00 | 48/90 | 6.2e-01 | +0.00 |
| O-DSA16 | 71.09 | -0.01 | 34/90 | 5.7e-02 | -0.00 |
| O-DSA64 | 71.09 | -0.00 | 40/90 | 4.7e-01 | -0.00 |
| O-DIAG32 | 71.09 | -0.01 | 40/90 | 5.2e-02 | -0.01 |
| O-RND32 | 71.10 | +0.00 | 48/90 | 2.9e-01 | +0.00 |
| O-WPC32 | 71.10 | +0.01 | 40/90 | 3.4e-01 | +0.00 |
| O-FULL | 71.88 | +0.78 | 90/90 | 1.7e-16 | +0.48 |
| MIX-DSA32 | 71.10 | +0.00 | 46/90 | 6.4e-01 | +0.00 |

## Verdict (T)

- (a) dACC O-DSA32 +0.00 (48/90): fail (>= +0.50, >= 60/90)
- (b) O-DSA32 - O-RND32 -0.00: fail (>= +0.30)
- (c) dACC MIX-DSA32 +0.00: pass (>= 0.00)

**NO-GO**
