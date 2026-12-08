# R1 / RTL identification (PILOT_RTL_ID.md), RTX 5080 (amendment RTL-A1), dinov2_l14_lc, seeds 1-3, ratio 0.50

Unit = (stream, domain), seed mean, 90 units. Class = (logsm V + logsm D)/2 in every arm (ACC identical).

| Arm | score | ACC | AUROC | H |
|---|---|---|---|---|
| T | Z(eA) + Z(eD) | 70.79 | 86.78 | 77.64 |
| T-R | Z(rA) + Z(eD) | 70.79 | 86.94 | 77.69 |
| P | Z(eV) + Z(eD) | 70.79 | 86.54 | 77.57 |
| P-R | Z(rV) + Z(eD) | 70.79 | 87.18 | 77.83 |
| A-only | Z(eA) | 70.79 | 86.30 | 77.38 |
| A-only-R | Z(rA) | 70.79 | 86.24 | 77.32 |

| Contrast | dAUROC | dH | wins | Wilcoxon p |
|---|---|---|---|---|
| T-R - T | +0.16 | +0.05 | 66/90 | 4.7e-04 |
| P-R - P | +0.64 | +0.25 | 83/90 | 2.8e-12 |
| A-only-R - A-only | -0.06 | -0.06 | 54/90 | 8.5e-01 |
| P - T | -0.24 | -0.07 | 34/90 | 5.1e-02 |

### Per stream dH

| Stream | (T-R) - T | (P-R) - P |
|---|---|---|
| places365 | +0.18 | +0.48 |
| textures | +0.13 | +0.28 |
| inaturalist | +0.09 | +0.15 |
| sun | +0.14 | +0.28 |
| ssb_hard | -0.25 | +0.03 |
| ninco | -0.02 | +0.29 |

Mean per-batch Pearson r(s_hat, energy): A 0.931, V 0.880

- **R1-TRIADE**: +0.05 H (66/90); criterion >= +0.30 with >= 60/90 -> **NO-GO**
- **R1-PACE**: +0.25 H (83/90); criterion >= +0.30 with >= 60/90 -> **NO-GO**

## Parity gate (RTL-A1)

| arm / metric | RTL reference arm | TABLES_PART2_5080 | abs diff |
|---|---|---|---|
| T|acc | 70.789931 | 70.789931 | 0.0e+00 |
| T|auroc | 86.780202 | 86.780202 | 0.0e+00 |
| T|h | 77.644842 | 77.644842 | 1.4e-14 |
| P|acc | 70.789931 | 70.789931 | 0.0e+00 |
| P|auroc | 86.539442 | 86.539442 | 0.0e+00 |
| P|h | 77.572624 | 77.572624 | 2.8e-14 |

**PASS**
