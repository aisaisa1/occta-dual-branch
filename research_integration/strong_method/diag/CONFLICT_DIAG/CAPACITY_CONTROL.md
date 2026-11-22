# Capacity control: update set vs second prompt (3060, descriptive, no selection)

Energy AUROC / ACC, seed-averaged per (stream, domain) unit, then mean over units. Two-model detectors average per-sample energies; two-model classifiers average logits. F2s = PO_LR of seed s with PO_LR of seed s+1 (cyclic), only where the sample order is identical.

## imagenet_c (90 units; F2s available on 90)

| detector | prompts | update set | AUROC |
|---|---|---|---|
| A0 (DOCO) | 1 | FILTERED | 83.55 |
| F1 = PO_LR | 1 | FILTERED | 83.49 |
| F2 = PO_LR + A0 | 2 | FILTERED + FILTERED | 84.47 |
| F2s = PO_LR + PO_LR(other seed) | 2 | FILTERED + FILTERED | 84.21 |
| A1 = PO_LR_ALL | 1 | ALL | 86.10 |
| FA = PO_LR + PO_LR_ALL | 2 | FILTERED + ALL | 86.26 |

| paired contrast (AUROC) | mean diff | wins | Wilcoxon p |
|---|---|---|---|
| F2 - F1 | +0.98 | 84/90 | 4.6e-15 |
| A1 - F1 | +2.61 | 82/90 | 8.5e-13 |
| A1 - F2 | +1.63 | 72/90 | 7.2e-10 |
| F2s - F1 | +0.72 | 90/90 | 1.7e-16 |
| A1 - F2s | +1.89 | 78/90 | 1.0e-10 |
| FA - A1 | +0.16 | 50/90 | 1.6e-01 |

| classifier | ACC |
|---|---|
| F1 = PO_LR | 66.44 |
| F2 = PO_LR + A0 (mean logits) | 66.92 |
| F2s = PO_LR + PO_LR(other seed) | 67.24 |
| A1 = PO_LR_ALL | 63.04 |

Systems at equal compute (per-domain H, then mean): V1 = PO_LR pred + own energy (1x); V2 = PO_LR pred + PO_LR_ALL energy (2x, VRDD-2x); F2 = PO_LR + A0 for both pred and energy (2x); F2s = PO_LR + PO_LR(other seed) (2x).

| paired contrast (H) | mean diff | wins | Wilcoxon p |
|---|---|---|---|
| H_V2 - H_V1 | +0.97 | 82/90 | 6.4e-12 |
| H_V2 - H_F2 | +0.27 | 58/90 | 1.9e-03 |
| H_V2 - H_F2s | +0.17 | 49/90 | 1.0e-01 |

## laion_c (36 units; F2s available on 36)

| detector | prompts | update set | AUROC |
|---|---|---|---|
| A0 (DOCO) | 1 | FILTERED | 60.06 |
| F1 = PO_LR | 1 | FILTERED | 62.12 |
| F2 = PO_LR + A0 | 2 | FILTERED + FILTERED | 62.74 |
| F2s = PO_LR + PO_LR(other seed) | 2 | FILTERED + FILTERED | 63.46 |
| A1 = PO_LR_ALL | 1 | ALL | 65.47 |
| FA = PO_LR + PO_LR_ALL | 2 | FILTERED + ALL | 66.39 |

| paired contrast (AUROC) | mean diff | wins | Wilcoxon p |
|---|---|---|---|
| F2 - F1 | +0.62 | 29/36 | 4.5e-03 |
| A1 - F1 | +3.35 | 27/36 | 2.1e-03 |
| A1 - F2 | +2.73 | 22/36 | 4.0e-02 |
| F2s - F1 | +1.34 | 29/36 | 1.6e-05 |
| A1 - F2s | +2.01 | 21/36 | 5.5e-02 |
| FA - A1 | +0.92 | 20/36 | 6.6e-02 |

| classifier | ACC |
|---|---|
| F1 = PO_LR | 24.32 |
| F2 = PO_LR + A0 (mean logits) | 25.35 |
| F2s = PO_LR + PO_LR(other seed) | 26.25 |
| A1 = PO_LR_ALL | 17.77 |

Systems at equal compute (per-domain H, then mean): V1 = PO_LR pred + own energy (1x); V2 = PO_LR pred + PO_LR_ALL energy (2x, VRDD-2x); F2 = PO_LR + A0 for both pred and energy (2x); F2s = PO_LR + PO_LR(other seed) (2x).

| paired contrast (H) | mean diff | wins | Wilcoxon p |
|---|---|---|---|
| H_V2 - H_V1 | +0.44 | 26/36 | 6.9e-03 |
| H_V2 - H_F2 | -1.20 | 13/36 | 1.9e-02 |
| H_V2 - H_F2s | -1.94 | 3/36 | 3.0e-07 |
