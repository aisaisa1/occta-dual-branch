# Diagnosis: does OOD-filtered adaptation erode detection? (3060, descriptive, no selection)

FILTERED = update set chosen by DOCO routing (A0, PO_LR). ALL = every sample enters the update (A0_ALL, PO_LR_ALL).
Paired over (stream, domain) units, seed-averaged. Caveats in conflict_diag.py docstring.

## imagenet_c

### D1 trade-off: ALL - FILTERED

| pair | seeds | n | dACC | dAUROC | dAUROC wins | Wilcoxon p (AUROC) | d dprime |
|---|---|---|---|---|---|---|---|
| PO_LR_ALL - PO_LR | 1,2,3 | 90 | -3.40 | +2.61 | 82/90 | 8.5e-13 | +0.336 |
| A0_ALL - A0 | 1 | 15 | -2.12 | +3.56 | 15/15 | 6.1e-05 | +0.235 |
| A0_ALL - A0 | 2 | 10 | -2.27 | +3.01 | 10/10 | 2.0e-03 | +0.181 |

### D2 detection gap along the stream: AUROC(PO_LR_ALL) - AUROC(PO_LR) by domain index

| idx | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mean gap | +4.24 | +3.13 | +3.08 | +1.91 | +2.08 | +2.47 | +2.44 | +1.81 | +2.55 | +2.50 | +2.82 | +3.68 | +1.72 | +2.07 | +2.65 |

Seed-streams: 18. Slope of gap per domain step: mean -0.053 pp (positive in 5/18, t-test p 2.4e-01). First 5 domains mean gap +2.89, last 5 +2.59 (late - early -0.30, Wilcoxon p 3.0e-01).

### D3 unknowns admitted to the filtered update (FA_U %) and knowns rejected (FR_S %) by domain index

| arm | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | mean |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A0 fa_u | 27.6 | 29.3 | 29.8 | 28.3 | 29.9 | 29.0 | 29.0 | 28.8 | 28.3 | 28.2 | 29.2 | 27.3 | 31.8 | 29.2 | 28.9 | 29.0 |
| A0 fr_s | 39.3 | 35.8 | 34.6 | 37.0 | 38.6 | 36.1 | 36.0 | 29.6 | 29.6 | 25.1 | 19.3 | 27.5 | 32.5 | 25.5 | 25.2 | 31.5 |
| PO_LR fa_u | 27.8 | 29.2 | 29.9 | 28.1 | 29.6 | 28.9 | 28.7 | 28.6 | 27.6 | 28.4 | 28.8 | 28.1 | 31.7 | 29.2 | 28.6 | 28.9 |
| PO_LR fr_s | 39.2 | 35.1 | 34.0 | 36.4 | 39.1 | 35.4 | 36.0 | 29.6 | 30.3 | 26.0 | 20.6 | 30.2 | 34.8 | 26.7 | 26.6 | 32.0 |

### D4 energy (LSE) of knowns / unknowns and d' (seed-averaged mean over units)

| arm | E known | E unknown | d' | AUROC | ACC |
|---|---|---|---|---|---|
| A0 | 8.692 | 7.886 | 1.631 | 83.549 | 65.260 |
| PO_LR | 8.773 | 7.979 | 1.637 | 83.487 | 66.439 |
| PO_LR_ALL | 8.757 | 7.538 | 1.973 | 86.097 | 63.039 |

## laion_c

### D1 trade-off: ALL - FILTERED

| pair | seeds | n | dACC | dAUROC | dAUROC wins | Wilcoxon p (AUROC) | d dprime |
|---|---|---|---|---|---|---|---|
| PO_LR_ALL - PO_LR | 1,2,3 | 36 | -6.55 | +3.35 | 27/36 | 2.1e-03 | +0.205 |

### D2 detection gap along the stream: AUROC(PO_LR_ALL) - AUROC(PO_LR) by domain index

| idx | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| mean gap | +3.89 | +5.73 | +7.65 | +1.13 | +1.69 | +0.00 |

Seed-streams: 18. Slope of gap per domain step: mean -1.089 pp (positive in 6/18, t-test p 3.1e-02). First 2 domains mean gap +4.81, last 2 +0.85 (late - early -3.97, Wilcoxon p 1.5e-01).

### D3 unknowns admitted to the filtered update (FA_U %) and knowns rejected (FR_S %) by domain index

| arm | 0 | 1 | 2 | 3 | 4 | 5 | mean |
|---|---|---|---|---|---|---|---|
| A0 fa_u | 37.6 | 38.2 | 35.7 | 34.6 | 41.8 | 42.2 | 38.4 |
| A0 fr_s | 59.3 | 58.1 | 54.3 | 51.1 | 59.2 | 60.9 | 57.2 |
| PO_LR fa_u | 38.0 | 37.9 | 34.7 | 34.2 | 44.1 | 44.4 | 38.9 |
| PO_LR fr_s | 58.1 | 56.1 | 50.2 | 48.9 | 57.5 | 58.3 | 54.8 |

### D4 energy (LSE) of knowns / unknowns and d' (seed-averaged mean over units)

| arm | E known | E unknown | d' | AUROC | ACC |
|---|---|---|---|---|---|
| A0 | 7.918 | 7.797 | 0.372 | 60.063 | 21.943 |
| PO_LR | 8.022 | 7.847 | 0.458 | 62.123 | 24.322 |
| PO_LR_ALL | 7.630 | 7.255 | 0.663 | 65.474 | 17.771 |
