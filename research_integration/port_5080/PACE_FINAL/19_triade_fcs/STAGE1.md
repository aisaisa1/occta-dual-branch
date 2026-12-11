# SM15 / TRIADE-FCS, stage 1: stacking check on seen images (RTX 5080 logits, CPU)

Protocol: strong_method/PROTOCOL_SM15_TRIADE_FCS.md (frozen). T-M1-FCS = T-M1 with full-covariance recolouring of branch A to the offline 30k source statistics.

Gates: P1 (T, PACE == tables_part2) max |d| 0.0; P2 (T-M1 == SM13 stage 2) max |d| 0.0; P3 labels True; P4 port (T-FCS - T) IN-C +0.9503 (3060 +0.9543), LAION +0.2209 (3060 +0.2103) -> True; P5 sha True -> **PASS**

| rule | comparison | mean [CI95] wins | threshold | ok |
|---|---|---|---|---|
| S1a | IN-C T-M1-FCS - T-M1, dH | +1.112 [+0.434, +1.864] 48/75 | >= +0.50, CI lo > 0, >= 45/75 | True |
| S1b | IN-C T-M1-FCS - PACE, dH | +1.248 [+0.731, +1.819] 69/75 | >= +0.30 | True |
| S1c | LAION int3 T-M1-FCS - PACE, dH | +1.945 [+1.508, +2.421] 33/36 | >= +0.30 | True |
| S1c | LAION int3 T-M1-FCS - T-M1, dH | +0.217 [+0.006, +0.445] 22/36 | >= 0 | |
| S1d | IN-C T-M1-FCS - T-M1-FCDIAG, dAUROC | +2.420 [+0.957, +4.020] 48/75 | >= +0.50 | True |
| desc | IN-C T-M1 - PACE, dH | +0.137 [-0.076, +0.338] 46/75 | | |
| desc | LAION int3 T-M1 - PACE, dH | +1.728 [+1.217, +2.279] 31/36 | | |

**IN-C sev 5, 5 confirmatory streams, seeds 1-3** (mean over domains and seeds)

| arm | ACC | AUROC | H |
|---|---|---|---|
| PACE | 70.80 | 86.90 | 77.69 |
| T | 70.80 | 86.80 | 77.61 |
| T-M1 | 71.13 | 86.80 | 77.82 |
| T-FCS | 70.80 | 89.20 | 78.72 |
| T-M1-FCS | 71.13 | 89.20 | 78.93 |
| T-M1-FCDIAG | 71.13 | 86.78 | 77.81 |

**LAION-C int 3, seeds 1-3** (mean over domains and seeds)

| arm | ACC | AUROC | H |
|---|---|---|---|
| PACE | 27.40 | 64.14 | 35.03 |
| T | 27.40 | 66.19 | 35.22 |
| T-M1 | 28.91 | 66.19 | 36.76 |
| T-FCS | 27.40 | 66.71 | 35.44 |
| T-M1-FCS | 28.91 | 66.71 | 36.98 |
| T-M1-FCDIAG | 28.91 | 66.19 | 36.77 |

**IN-C** per stream (seed mean; dAUROC / dH)

| stream | T-M1 H | FCS - T-M1 | FCS - PACE | FCS - FCDIAG | T-M1 - PACE |
|---|---|---|---|---|---|
| places365 | 78.09 | +0.42 / +0.17 | +2.36 / +1.26 | +0.46 / +0.19 | +1.95 / +1.09 |
| textures | 78.42 | +1.83 / +0.72 | +1.95 / +1.06 | +1.83 / +0.72 | +0.13 / +0.34 |
| inaturalist | 82.46 | -0.42 / -0.13 | -0.19 / +0.13 | -0.43 / -0.14 | +0.24 / +0.26 |
| sun | 81.19 | -0.52 / -0.19 | +0.32 / +0.46 | -0.54 / -0.19 | +0.84 / +0.64 |
| ssb_hard (near) | 70.45 | +7.60 / +3.68 | +6.34 / +3.24 | +7.68 / +3.72 | -1.26 / -0.44 |
| ninco (near) | 76.60 | +3.53 / +1.48 | +3.08 / +1.36 | +3.56 / +1.49 | -0.45 / -0.12 |

**LAION-C int 3** per stream (seed mean; dAUROC / dH)

| stream | T-M1 H | FCS - T-M1 | FCS - PACE | FCS - FCDIAG | T-M1 - PACE |
|---|---|---|---|---|---|
| places365 | 36.22 | -0.66 / -0.05 | -0.46 / +0.86 | -0.61 / -0.04 | +0.20 / +0.91 |
| textures | 36.74 | +0.64 / +0.12 | +1.54 / +1.90 | +0.64 / +0.12 | +0.90 / +1.78 |
| inaturalist | 38.17 | -1.96 / -0.18 | +6.98 / +3.59 | -1.97 / -0.18 | +8.94 / +3.78 |
| sun | 39.15 | -0.92 / -0.19 | +1.55 / +1.69 | -0.93 / -0.19 | +2.47 / +1.87 |
| ssb_hard (near) | 34.64 | +3.60 / +1.04 | +2.76 / +1.39 | +3.60 / +1.04 | -0.84 / +0.35 |
| ninco (near) | 35.66 | +2.44 / +0.56 | +3.04 / +2.25 | +2.38 / +0.56 | +0.60 / +1.68 |

FC map cost: 52.3 ms per 64-sample batch (CPU, numpy).

## Stage 1: **PASS** -> stage 2 (LAION-C int 1) authorised
