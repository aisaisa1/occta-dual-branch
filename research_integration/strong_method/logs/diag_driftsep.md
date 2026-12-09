# DIAG_DRIFTSEP (PILOT_DRIFTSEP.md), RTX 3060 stored logits, identification only (not paper numbers)

## T1. Drift to the clean source (seed 1, 90 units, knowns; mean over units)

| Method | ACC | cos to clean source | CKA | agree with clean source pred (%) | R_cls | S_ku |
|---|---|---|---|---|---|---|
| DOCO† | 65.57 | 0.6803 | 0.5293 | 70.33 | 1.1500 | 0.0828 |
| V | 66.54 | 0.6911 | 0.5401 | 71.42 | 1.1520 | 0.0639 |
| A | 63.35 | 0.6456 | 0.4988 | 67.74 | 1.2019 | 0.0472 |
| K2(V) | 66.60 | 0.6865 | 0.5409 | 71.49 | 1.1560 | 0.0582 |
| K2(A) | 63.41 | 0.6437 | 0.4995 | 67.81 | 1.2022 | 0.0452 |
| clean source (same knowns) | 84.33 | 1 | 1 | 100 | 0.7293 | - |

## T2. Separation, seeds 1-3 (270 units; mean ± SD over the 3 seed means)

| Method | ACC | R_cls (lower = better) | S_ku (higher = better) |
|---|---|---|---|
| DOCO† | 65.2597 ± 0.2670 | 1.1503 ± 0.0020 | 0.0867 ± 0.0060 |
| V | 66.4394 ± 0.1137 | 1.1528 ± 0.0040 | 0.0644 ± 0.0021 |
| A | 63.0386 ± 0.3097 | 1.2159 ± 0.0124 | 0.0468 ± 0.0004 |
| K2(V) | 66.4934 ± 0.1211 | 1.1567 ± 0.0041 | 0.0587 ± 0.0022 |
| K2(A) | 63.1083 ± 0.2973 | 1.2163 ± 0.0126 | 0.0448 ± 0.0003 |

## Q1. R_cls(method) > R_cls(clean) per unit (seed 1)

- DOCO†: 88/90 units above the clean source
- V: 89/90 units above the clean source
- A: 87/90 units above the clean source
- K2(V): 90/90 units above the clean source
- K2(A): 87/90 units above the clean source

## Q2. Spearman R_cls vs ACC across the 90 seed-1 units

- DOCO†: rho -0.947 (p 5.0e-45)
- V: rho -0.954 (p 1.2e-47)
- A: rho -0.920 (p 1.9e-37)
- K2(V): rho -0.955 (p 2.4e-48)
- K2(A): rho -0.920 (p 1.6e-37)
- V, R_cls / R_clean vs ACC loss to the clean source: rho +0.954 (p 1.2e-47)

## Q3. Paired differences over 270 units (wins = units with the better direction)

- K2(V) - V, R_cls: mean +0.0039, better in 14/270, Wilcoxon p 3.7e-44
- K2(V) - V, S_ku: mean -0.0057, better in 0/270, Wilcoxon p 4.9e-46
- K2(A) - A, R_cls: mean +0.0004, better in 122/270, Wilcoxon p 1.3e-02
- K2(A) - A, S_ku: mean -0.0020, better in 1/270, Wilcoxon p 5.0e-46
- V - DOCO†, R_cls: mean +0.0025, better in 115/270, Wilcoxon p 6.3e-02
- V - DOCO†, S_ku: mean -0.0223, better in 37/270, Wilcoxon p 2.9e-33
- A - V, R_cls: mean +0.0631, better in 74/270, Wilcoxon p 3.8e-19
- A - V, S_ku: mean -0.0175, better in 43/270, Wilcoxon p 4.7e-33

## Q4. cos to clean source along the domain index (seed 1, mean over 6 streams)

| Method | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | slope per domain |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| DOCO† | 0.634 | 0.664 | 0.662 | 0.578 | 0.577 | 0.609 | 0.611 | 0.697 | 0.722 | 0.756 | 0.863 | 0.682 | 0.648 | 0.755 | 0.747 | +0.0105 |
| V | 0.625 | 0.662 | 0.664 | 0.594 | 0.576 | 0.634 | 0.627 | 0.719 | 0.729 | 0.766 | 0.872 | 0.692 | 0.666 | 0.773 | 0.767 | +0.0119 |
| A | 0.615 | 0.635 | 0.632 | 0.555 | 0.490 | 0.592 | 0.573 | 0.666 | 0.690 | 0.706 | 0.842 | 0.624 | 0.601 | 0.732 | 0.731 | +0.0104 |
| K2(V) | 0.622 | 0.657 | 0.659 | 0.591 | 0.572 | 0.631 | 0.623 | 0.714 | 0.724 | 0.761 | 0.863 | 0.688 | 0.663 | 0.767 | 0.761 | +0.0117 |
| K2(A) | 0.614 | 0.632 | 0.629 | 0.554 | 0.487 | 0.589 | 0.570 | 0.664 | 0.688 | 0.705 | 0.839 | 0.623 | 0.600 | 0.730 | 0.729 | +0.0105 |

The corruption changes at every domain, so the curve mixes corruption difficulty with drift; read the gap between methods at the same index, not the absolute slope.
