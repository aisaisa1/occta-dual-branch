# PART 11 B (A11): K2 effect vs unknown ratio, ViT-only and full PACE (Fig 2(b))

**replay; PART 11 A ON-R FAIL (literal), replay within 0.01 H per closure amendment**

IN-C sev 5, seed 1, **exploratory**. Point = mean over 90 (stream, domain) units; CI95 = cluster bootstrap over the
6 OOD streams (B 10000, seed 0). r > 0.5 rows come from PART 7 (A7): knowns reduced, about 5000 unknowns, **non-native (A7)**. Full PACE r 0.75 / 0.90 computed now with the PART 8 code path (K2 and fusion replayed on the stored PO_LR trajectory; K2 never feeds back into the prompt update). 5080 numbers only.

Gates: P8-parity (r 0.10/0.25/0.50 recomputed == PART 8 per_domain_results.csv bitwise, 540 rows) = True; S0 = True; DINOv2 ids at r 0.75/0.90: 1092510 reused from the r 0.50 cache, 1890 newly inferred.

| r | native | system | ΔH [CI95] | ΔACC [CI95] | ΔAUROC [CI95] |
|---|---|---|---|---|---|
| 0.10 | native | ViT-only (F+K2 - F) | +0.74 [+0.61, +0.85] | +0.14 [+0.11, +0.18] | +1.64 [+1.26, +1.97] |
| 0.10 | native | PACE full (S2 - S1) | +0.33 [+0.27, +0.40] | +0.04 [+0.02, +0.06] | +0.77 [+0.58, +0.93] |
| 0.25 | native | ViT-only (F+K2 - F) | +0.83 [+0.59, +1.06] | +0.09 [+0.06, +0.12] | +1.92 [+1.37, +2.49] |
| 0.25 | native | PACE full (S2 - S1) | +0.40 [+0.30, +0.50] | +0.04 [+0.01, +0.06] | +0.90 [+0.64, +1.19] |
| 0.50 | native | ViT-only (F+K2 - F) | +0.73 [+0.48, +0.94] | +0.07 [+0.03, +0.11] | +1.69 [+1.15, +2.14] |
| 0.50 | native | PACE full (S2 - S1) | +0.41 [+0.34, +0.48] | +0.10 [+0.04, +0.17] | +0.82 [+0.55, +1.04] |
| 0.75 | non-native (A7) | ViT-only (F+K2 - F) | +0.68 [+0.42, +0.94] | +0.10 [+0.05, +0.15] | +1.53 [+1.01, +1.96] |
| 0.75 | non-native (A7) | PACE full (S2 - S1) | +0.41 [+0.33, +0.49] | +0.15 [+0.10, +0.20] | +0.72 [+0.50, +0.92] |
| 0.90 | non-native (A7) | ViT-only (F+K2 - F) | +0.67 [+0.42, +0.96] | +0.14 [+0.09, +0.19] | +1.48 [+0.99, +2.01] |
| 0.90 | non-native (A7) | PACE full (S2 - S1) | +0.36 [+0.20, +0.54] | +0.16 [+0.07, +0.23] | +0.61 [+0.34, +0.92] |

## Statements (from the numbers above)

- ViT-only (F+K2 - F): CI lower bound of ΔH_K2 > 0 at r = 0.10, 0.25, 0.50, 0.75, 0.90; not > 0 at r = none.
- PACE full (S2 - S1): CI lower bound of ΔH_K2 > 0 at r = 0.10, 0.25, 0.50, 0.75, 0.90; not > 0 at r = none.
- K2 effect with DINOv2 (PACE full) is smaller than without (ViT-only) at r = 0.10, 0.25, 0.50, 0.75, 0.90 (5/5 ratios); per ratio: 0.10: +0.33 vs +0.74; 0.25: +0.40 vs +0.83; 0.50: +0.41 vs +0.73; 0.75: +0.41 vs +0.68; 0.90: +0.36 vs +0.67.
- Sign at r 0.10: ViT-only ΔH +0.74 (positive), PACE full ΔH +0.33 (positive).

Single seed (seed 1) throughout; seeds 2-3 are a later, separate decision. Files: `ratio_full.csv`, `fig2b.pdf`, `fig2b.png`, `full_pace_per_domain_r075_r090.csv`, `dino_reuse_manifest.csv`, `gates.json`. Code: `research_integration/port_5080/pace_final/p11_ratio_full.py`.
