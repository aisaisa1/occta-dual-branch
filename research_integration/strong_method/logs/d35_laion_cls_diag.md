# d35 Known-sample failure anatomy, LAION-C vs IN-C (3060, seeds 1-3, descriptive)

F = K2(PO_LR), DOCO = DOCO+P1 (seed 1 P1 cache, seeds 2-3 A0), D = DINOv2-L lc, fused = (logsm F + logsm D)/2 (TRIADE/PACE class). Admitted = PO_LR native routing `used`.

## imagenet_c (1,347,840 known predictions)

| subset | share | ACC F | ACC DOCO | ACC DINO | ACC fused | F - DOCO | fused top-5 |
|---|---|---|---|---|---|---|---|
| all | 100.0% | 66.49 | 65.26 | 62.94 | 71.10 | +1.23 | 89.27 |
| admitted | 68.0% | 81.22 | 80.07 | 74.46 | 82.71 | +1.16 | 96.29 |
| rejected | 32.0% | 35.18 | 33.78 | 38.45 | 46.41 | +1.40 | 74.37 |

True-class rank (share of knowns):

| model | top-1 | top-5 | top-20 | rank > 100 | median rank |
|---|---|---|---|---|---|
| fused | 71.10 | 89.27 | 95.01 | 1.73 | 0 |
| F | 66.49 | 86.51 | 93.84 | 2.25 | 0 |
| DINO | 62.98 | 82.26 | 90.02 | 4.29 | 0 |

Both wrong (F and DINO): share of knowns 24.29%, of which fused top-5 56.98%

Per domain:

| domain | admitted | ACC F | ACC DOCO | ACC DINO | ACC fused | fused top-5 | median rank fused |
|---|---|---|---|---|---|---|---|
| 00_gaussian_noise | 60.8% | 61.21 | 61.58 | 55.31 | 65.29 | 85.84 | 0 |
| 01_shot_noise | 64.9% | 63.47 | 63.72 | 56.91 | 67.35 | 87.19 | 0 |
| 02_impulse_noise | 66.0% | 64.32 | 64.09 | 59.84 | 69.58 | 88.17 | 0 |
| 03_defocus_blur | 63.6% | 57.46 | 55.41 | 54.79 | 64.26 | 85.09 | 0 |
| 04_glass_blur | 60.9% | 54.82 | 53.75 | 35.76 | 54.09 | 75.76 | 0 |
| 05_motion_blur | 64.6% | 61.60 | 59.01 | 63.88 | 69.24 | 88.66 | 0 |
| 06_zoom_blur | 64.0% | 60.76 | 58.66 | 61.68 | 67.24 | 86.65 | 0 |
| 07_snow | 70.4% | 69.83 | 67.40 | 73.10 | 76.96 | 93.07 | 0 |
| 08_frost | 69.7% | 70.80 | 69.47 | 61.94 | 73.43 | 91.03 | 0 |
| 09_fog | 74.0% | 73.96 | 72.05 | 69.67 | 77.32 | 93.35 | 0 |
| 10_brightness | 79.4% | 80.62 | 80.27 | 81.51 | 83.81 | 96.98 | 0 |
| 11_contrast | 69.8% | 68.09 | 66.97 | 68.37 | 74.85 | 92.14 | 0 |
| 12_elastic_transform | 65.2% | 63.47 | 62.13 | 48.22 | 64.64 | 85.12 | 0 |
| 13_pixelate | 73.3% | 73.38 | 71.84 | 77.20 | 79.55 | 95.25 | 0 |
| 14_jpeg_compression | 73.4% | 73.61 | 72.56 | 75.92 | 78.86 | 94.82 | 0 |

## laion_c (539,136 known predictions)

| subset | share | ACC F | ACC DOCO | ACC DINO | ACC fused | F - DOCO | fused top-5 |
|---|---|---|---|---|---|---|---|
| all | 100.0% | 24.46 | 21.94 | 18.72 | 27.35 | +2.51 | 43.61 |
| admitted | 45.2% | 40.58 | 36.16 | 25.28 | 39.75 | +4.42 | 57.63 |
| rejected | 54.8% | 11.18 | 10.24 | 13.31 | 17.14 | +0.94 | 32.06 |

True-class rank (share of knowns):

| model | top-1 | top-5 | top-20 | rank > 100 | median rank |
|---|---|---|---|---|---|
| fused | 27.35 | 43.61 | 55.90 | 28.17 | 10 |
| F | 24.46 | 41.83 | 56.58 | 26.93 | 10 |
| DINO | 18.74 | 28.81 | 37.58 | 46.46 | 75 |

Both wrong (F and DINO): share of knowns 67.16%, of which fused top-5 18.73%

Per domain:

| domain | admitted | ACC F | ACC DOCO | ACC DINO | ACC fused | fused top-5 | median rank fused |
|---|---|---|---|---|---|---|---|
| 00_mosaic | 41.9% | 22.47 | 20.99 | 0.90 | 12.82 | 29.26 | 31 |
| 01_vertical_lines | 43.9% | 28.74 | 24.34 | 6.25 | 23.64 | 41.96 | 10 |
| 02_glitched | 49.8% | 41.10 | 33.00 | 24.68 | 42.96 | 64.86 | 1 |
| 03_luminance | 51.1% | 44.04 | 39.16 | 65.00 | 66.82 | 87.46 | 0 |
| 04_geometric_shapes | 42.5% | 6.31 | 8.98 | 15.38 | 17.60 | 33.85 | 19 |
| 05_sticker | 41.7% | 4.08 | 5.19 | 0.08 | 0.25 | 4.25 | 285 |

