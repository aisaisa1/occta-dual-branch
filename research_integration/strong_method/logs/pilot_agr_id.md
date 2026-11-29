# AGR identification (PILOT_AGR_ID.md), RTX 3060 IN-C, seeds 1-3, ratio 0.50

Score (unchanged in every arm) AUROC mean 86.97. Unit = (stream, domain), seed mean, 90 units.

## Q1. Strata (knowns)

| Seed | stratum | share | ACC V (PO_LR) | ACC A (PO_LR_ALL) | ACC D (DINOv2) | ACC TRIADE fused | union V or D |
|---|---|---|---|---|---|---|---|
| all | agree | 78.6% | 75.94 | 75.94 | 70.38 | 78.39 | 82.38 |
| all | disagree | 21.4% | 31.72 | 15.87 | 35.53 | 44.26 | 51.14 |
| 1 | agree | 79.0% | 75.98 | 75.98 | 70.33 | 78.43 | 82.41 |
| 1 | disagree | 21.0% | 31.42 | 16.27 | 35.21 | 43.89 | 50.97 |
| 2 | agree | 78.2% | 75.96 | 75.96 | 70.48 | 78.42 | 82.43 |
| 2 | disagree | 21.8% | 31.89 | 15.63 | 35.86 | 44.62 | 51.37 |
| 3 | agree | 78.8% | 75.88 | 75.88 | 70.34 | 78.31 | 82.31 |
| 3 | disagree | 21.2% | 31.83 | 15.70 | 35.50 | 44.27 | 51.06 |

Unknowns: branch agreement 50.5% (knowns 78.6%); AUROC of disagreement as unknown indicator 64.07 (descriptive).

Criterion (a): disagree share 21.4% (>= 10), disagree ACC D - V +3.81, agree ACC V - D +5.55 -> pass

## Q2. Two-weight oracle ceiling (rows w_agree, cols w_disagree; mean H over 90 units)

| w_agree \ w_dis | 0.0 | 0.25 | 0.5 | 0.75 | 1.0 |
|---|---|---|---|---|---|
| 0.0 | 72.38 | 73.16 | 73.75 | 73.45 | 71.98 |
| 0.25 | 75.10 | 75.82 | 76.38 | 76.08 | 74.68 |
| 0.5 | 76.69 | 77.38 | 77.90 | 77.61 | 76.25 |
| 0.75 | 76.42 | 77.11 | 77.63 | 77.32 | 75.96 |
| 1.0 | 75.51 | 76.21 | 76.73 | 76.43 | 75.03 |

base (0.5, 0.5): ACC 71.10, H 77.90; BLIND* (0.5, 0.5): ACC 71.10, H 77.90; AGR* (0.5, 0.5): ACC 71.10, H 77.90

| Contrast | dACC | dH | wins | Wilcoxon p |
|---|---|---|---|---|
| AGR* - BLIND* | +0.00 | +0.00 | 0/90 | 1.0e+00 |
| AGR* - base | +0.00 | +0.00 | 0/90 | 1.0e+00 |
| BLIND* - base | +0.00 | +0.00 | 0/90 | 1.0e+00 |

### AGR* per stream (H, vs base)

| Stream | base H | AGR* H | dH |
|---|---|---|---|
| places365 | 78.16 | 78.16 | +0.00 |
| textures | 78.49 | 78.49 | +0.00 |
| inaturalist | 82.51 | 82.51 | +0.00 |
| sun | 81.22 | 81.22 | +0.00 |
| ssb_hard | 70.31 | 70.31 | +0.00 |
| ninco | 76.74 | 76.74 | +0.00 |

## Verdict
(a) pass; (b) AGR*-BLIND* +0.00 (0/90), AGR*-base +0.00 (0/90) -> fail

**NO-GO**
