# SM15 / TRIADE-FCS, stage 2: held-out LAION-C intensity 1 (RTX 5080)

| rule | comparison | mean [CI95] wins | threshold | ok |
|---|---|---|---|---|
| D1 | T-M1-FCS - PACE, dH | +1.425 [+0.929, +1.957] 32/36 | >= +0.30, CI lo > 0, >= 24/36 | True |
| D2 | T-M1-FCS - T-M1, dH | +0.825 [+0.107, +1.640] 22/36 | >= 0 | True |
| D3 | near-OOD T-M1-FCS - T-M1, dAUROC | +6.512 [+5.181, +7.956] 12/12 | > 0 | True |
| desc | far-OOD T-M1-FCS - T-M1, dAUROC | -0.769 [-1.245, -0.217] 10/24 | | |
| desc | T-M1-FCS - T-M1-FCDIAG, dAUROC | +1.702 [+0.088, +3.499] 22/36 | | |
| desc | T-M1 - PACE, dH | +0.600 [+0.256, +0.925] 28/36 | | |

**LAION-C int 1, seeds 1-3** (mean over domains and seeds)

| arm | ACC | AUROC | H |
|---|---|---|---|
| PACE | 73.06 | 86.75 | 79.02 |
| T | 73.06 | 87.71 | 79.36 |
| T-M1 | 73.46 | 87.71 | 79.62 |
| T-FCS | 73.06 | 89.37 | 80.19 |
| T-M1-FCS | 73.46 | 89.37 | 80.44 |
| T-M1-FCDIAG | 73.46 | 87.67 | 79.60 |

**LAION-C int 1** per stream (seed mean; dAUROC / dH)

| stream | T-M1 H | FCS - T-M1 | FCS - PACE | FCS - FCDIAG | T-M1 - PACE |
|---|---|---|---|---|---|
| places365 | 78.85 | +0.62 / +0.28 | +2.35 / +1.27 | +0.70 / +0.31 | +1.72 / +1.00 |
| textures | 81.43 | -1.24 / -0.44 | +1.93 / +1.05 | -1.24 / -0.44 | +3.17 / +1.49 |
| inaturalist | 84.00 | -0.78 / -0.27 | -0.25 / +0.19 | -0.78 / -0.27 | +0.53 / +0.46 |
| sun | 82.58 | -1.68 / -0.61 | +0.18 / +0.40 | -1.67 / -0.61 | +1.85 / +1.01 |
| ssb_hard (near) | 72.70 | +8.22 / +3.95 | +6.69 / +3.38 | +8.37 / +4.03 | -1.53 / -0.57 |
| ninco (near) | 78.15 | +4.81 / +2.04 | +4.84 / +2.26 | +4.83 / +2.05 | +0.03 / +0.22 |

## Stage 2: **CONFIRMED**
