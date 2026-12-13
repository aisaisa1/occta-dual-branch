# FCR stage 0b (PILOT_FCR0.md), RTX 3060 IN-C stored logits, seed 1, r 0.50 (identification only)

| Arm | ACC | AUROC | H | dACC | dAUROC | dH | wins (ACC) | Wilcoxon p (ACC) |
|---|---|---|---|---|---|---|---|---|
| base | 71.16 | 86.90 | 77.91 | +0.00 | +0.00 | +0.00 | 0/90 | 1.0e+00 |
| O-FULL | 71.92 | 86.90 | 78.38 | +0.76 | +0.00 | +0.46 | 90/90 | 1.7e-16 |
| MIX-FULL | 71.99 | 86.90 | 78.43 | +0.82 | +0.00 | +0.51 | 88/90 | 2.6e-16 |
| MIX-EMA | 71.26 | 86.90 | 77.97 | +0.10 | +0.00 | +0.05 | 51/90 | 2.6e-02 |
| MIX-EMA-VA | 71.26 | 89.62 | 79.21 | +0.10 | +2.72 | +1.29 | 51/90 | 2.6e-02 |

### Per stream (MIX-EMA - base, dACC / dH)

- places365: +0.06 / +0.03
- textures: +0.14 / +0.09
- inaturalist: +0.11 / +0.06
- sun: +0.10 / +0.06
- ssb_hard: +0.12 / +0.06
- ninco: +0.05 / +0.03

## Verdict
- (a) MIX-EMA dACC +0.10 (51/90): fail (>= +0.40, >= 60/90)
- (b) MIX-EMA dH +0.05: fail (>= +0.25)

**NO-GO**
