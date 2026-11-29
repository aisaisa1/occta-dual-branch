clean source top-1 on these val images: (labels checked per stream below)

# CK2 identification (PILOT_CK2_ID.md), RTX 3060 IN-C, seeds 1-3, ratio 0.50

## Q1. Between-class share of the residual (eta2) vs permuted-label null

| Corruption | eta2 PO_LR_ALL after K2 | null mean | null 95% | sig | eta2 raw (pre-K2) | eta2 PO_LR after K2 |
|---|---|---|---|---|---|---|
| 00_gaussian_noise | 0.2739 | 0.1936 | 0.1939 | yes | 0.2837 | 0.2796 |
| 01_shot_noise | 0.2729 | 0.1936 | 0.1939 | yes | 0.2802 | 0.2728 |
| 02_impulse_noise | 0.2719 | 0.1936 | 0.1939 | yes | 0.2788 | 0.2693 |
| 03_defocus_blur | 0.2951 | 0.1936 | 0.1939 | yes | 0.3048 | 0.2900 |
| 04_glass_blur | 0.3179 | 0.1936 | 0.1939 | yes | 0.3270 | 0.2999 |
| 05_motion_blur | 0.2906 | 0.1936 | 0.1939 | yes | 0.2983 | 0.2814 |
| 06_zoom_blur | 0.3052 | 0.1936 | 0.1939 | yes | 0.3138 | 0.2960 |
| 07_snow | 0.2824 | 0.1936 | 0.1939 | yes | 0.2866 | 0.2646 |
| 08_frost | 0.2659 | 0.1936 | 0.1939 | yes | 0.2700 | 0.2582 |
| 09_fog | 0.2745 | 0.1936 | 0.1940 | yes | 0.2768 | 0.2573 |
| 10_brightness | 0.2792 | 0.1936 | 0.1940 | yes | 0.2728 | 0.2526 |
| 11_contrast | 0.2752 | 0.1936 | 0.1939 | yes | 0.2811 | 0.2667 |
| 12_elastic_transform | 0.3201 | 0.1936 | 0.1939 | yes | 0.3264 | 0.3013 |
| 13_pixelate | 0.2755 | 0.1936 | 0.1939 | yes | 0.2779 | 0.2645 |
| 14_jpeg_compression | 0.2739 | 0.1936 | 0.1939 | yes | 0.2759 | 0.2595 |

Significant corruptions: 15 / 15 (criterion a: >= 10)

## Q2. Oracle ceiling (unit = stream x domain, seed mean, 90 units)

### TK (TRIADE+K2, no DINOv2)

| Arm | ACC | AUROC | H |
|---|---|---|---|
| base | 66.49 | 86.48 | 74.78 |
| O-global | 66.52 | 85.60 | 74.45 |
| O-group16 | 66.74 | 85.41 | 74.51 |
| O-class | 66.75 | 79.18 | 72.02 |

| Contrast | dACC | dAUROC | dH | wins | Wilcoxon p |
|---|---|---|---|---|---|
| O-global - base | +0.03 | -0.87 | -0.33 | 6/90 | 7.0e-15 |
| O-group16 - O-global | +0.22 | -0.20 | +0.07 | 58/90 | 1.9e-03 |
| O-class - O-global | +0.23 | -6.42 | -2.43 | 15/90 | 9.1e-15 |
| O-class - base | +0.26 | -7.30 | -2.76 | 12/90 | 6.4e-15 |

### T (TRIADE+DINOv2+K2)

| Arm | ACC | AUROC | H |
|---|---|---|---|
| base | 71.10 | 86.97 | 77.90 |
| O-global | 71.11 | 86.50 | 77.71 |
| O-group16 | 71.24 | 86.43 | 77.77 |
| O-class | 71.20 | 83.88 | 76.72 |

| Contrast | dACC | dAUROC | dH | wins | Wilcoxon p |
|---|---|---|---|---|---|
| O-global - base | +0.01 | -0.47 | -0.19 | 11/90 | 9.7e-15 |
| O-group16 - O-global | +0.13 | -0.07 | +0.05 | 65/90 | 1.6e-06 |
| O-class - O-global | +0.09 | -2.62 | -0.99 | 13/90 | 6.4e-12 |
| O-class - base | +0.10 | -3.09 | -1.18 | 13/90 | 5.0e-13 |

## Verdict
(a) 15/15 -> pass; (b) O-class - O-global -0.99 (13/90), O-group16 - O-global +0.05 (65/90) -> fail

**NO-GO**
