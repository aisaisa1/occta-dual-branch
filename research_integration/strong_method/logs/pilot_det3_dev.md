# DET3 identification (PILOT_DET3_ID.md), RTX 3060, imagenet_c, seeds 1-3, ratio 0.50

Unit = (stream, domain), seed mean, 90 units. Class = TRIADE fusion in every arm (ACC identical).

| Arm | score | ACC | AUROC | H |
|---|---|---|---|---|
| T2 | Z(A) + Z(D) | 71.10 | 86.97 | 77.90 |
| P2 | Z(V) + Z(D) | 71.10 | 86.57 | 77.77 |
| DET3 | Z(V) + Z(A) + Z(D) | 71.10 | 87.63 | 78.17 |
| VA | Z(V) + Z(A) | 71.10 | 86.90 | 77.82 |

| Contrast | dAUROC | dH | wins | Wilcoxon p |
|---|---|---|---|---|
| DET3 - T2 | +0.66 | +0.26 | 75/90 | 2.2e-12 |
| DET3 - P2 | +1.07 | +0.39 | 78/90 | 5.8e-10 |
| P2 - T2 | -0.40 | -0.13 | 25/90 | 6.5e-04 |
| VA - T2 | -0.06 | -0.08 | 39/90 | 1.7e-01 |

### DET3 - T2 per stream

| Stream | dAUROC | dH |
|---|---|---|
| places365 | +0.11 | +0.04 |
| textures | +0.99 | +0.37 |
| inaturalist | +0.51 | +0.16 |
| sun | +0.94 | +0.33 |
| ssb_hard | +0.83 | +0.43 |
| ninco | +0.61 | +0.25 |

Mean per-domain correlation of the z-scored energies: V-A 0.855, V-D 0.638, A-D 0.681

## Verdict (dev)
DET3 - T2 +0.26 H (75/90); criterion >= +0.30 with >= 60/90 -> **NO-GO**
