# FCR stage 0c (PILOT_FCR0C.md), RTX 3060 IN-C stored logits, seed 1, r 0.50 (identification only)

| Arm | ACC | AUROC | H | dAUROC | dH | AUROC wins | Wilcoxon p (AUROC) |
|---|---|---|---|---|---|---|---|
| base | 71.16 | 86.90 | 77.91 | +0.00 | +0.00 | 0/90 | 1.0e+00 |
| A-TRAIN | 71.16 | 89.08 | 78.92 | +2.18 | +1.01 | 57/90 | 1.3e-06 |
| A-DIAG-TRAIN | 71.16 | 86.88 | 77.90 | -0.02 | -0.01 | 38/90 | 2.8e-06 |
| A-VALCLEAN | 71.16 | 89.62 | 79.15 | +2.72 | +1.23 | 63/90 | 6.0e-09 |

### Per stream dAUROC vs base (A-TRAIN / A-DIAG-TRAIN / A-VALCLEAN)

- places365: +0.36 / -0.04 / +0.90
- textures: +1.92 / -0.01 / +2.29
- inaturalist: -0.44 / +0.01 / -0.37
- sun: -0.69 / +0.01 / -0.41
- ssb_hard: +8.32 / -0.08 / +9.65
- ninco: +3.62 / -0.03 / +4.26

## Verdict
- (a) A-TRAIN dAUROC +2.18 (57/90): fail (>= +1.00, >= 60/90)
- (b) A-TRAIN dH +1.01: pass (>= +0.50)
- (c) A-TRAIN - A-DIAG-TRAIN dAUROC +2.21: pass (>= +0.50)

**NO-GO**
