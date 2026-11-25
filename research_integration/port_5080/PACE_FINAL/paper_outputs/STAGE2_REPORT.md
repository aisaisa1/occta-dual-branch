# Stage 2 (CPU, from stored logits): E1, E2, E4, E6, E7, E9 (ρ/α/eps), E11, E12, E8 B0, RTX 5080

**Status.** COMPLETE for every post-hoc arm.
- 36 stream-seeds: IN-C 6 × 3 and LAION-C 6 × 3. That is 126 domains per seed.
- Code: `pace_final/posthoc.py` and `pace_final/analysis.py`.
- Not done yet: M0 (Source-only) and E8 B1 (tier-1 GPU), E3 (GPU, running), and the Holm adjustment over the full
  family, which needs H3.

**Parity gate (PART5 section 3): PASS.** E1/E2 reproduce `TABLES_PART2_5080.json` exactly: 216 IN-C cells and 216
LAION-C cells, max |diff| = 0.0000. The reuse is therefore valid. K2G with default parameters is bitwise identical to
`final_tables_k2.K2`.

## Main results
Values are ACC / AUROC / H. IN-C is the mean of the 5 confirmatory streams (dev Places365 excluded). LAION-C is the
mean of all 6 streams. Seeds 1–3.

| Arm | IN-C | LAION-C |
|---|---|---|
| M1 DOCO | 64.94 / 83.96 / 72.80 | 22.08 / 60.37 / 30.66 |
| M2 PACE core (F+K2) | 66.32 / 85.69 / 74.38 | 24.63 / 63.99 / 33.36 |
| M3 DINOv2-L | 62.21 / 81.22 / 69.99 | 18.72 / 58.08 / 24.21 |
| M4 DOCO+DINO | 70.23 / 85.85 / 76.90 | 26.05 / 61.96 / 33.32 |
| M5 PACE+DINO | 70.80 / 86.90 / 77.69 | 27.40 / 64.14 / 35.03 |
| M6 TRIADE+DINO | 70.70 / 86.62 / 77.46 | 27.27 / 66.19 / 35.07 |
| M7 TRIADE+K2+DINO | 70.80 / 86.80 / 77.61 | 27.40 / 66.19 / 35.22 |

## Hypotheses
Method: 95% cluster bootstrap over streams, B = 10000. The Holm adjustment is partial: H3 has not been added yet.

| H | Comparison | ΔH (or Δ) | CI 95% | Status |
|---|---|---|---|---|
| H1a | M2−M1 IN-C | +1.59 | [1.28, 1.98] | supported |
| H1b | M2−M1 LAION | +2.70 | [1.53, 3.78] | supported |
| H1c | M5−M4 IN-C | +0.79 | [0.62, 1.00] | supported |
| H1d | M5−M4 LAION | +1.72 | [1.04, 2.32] | supported |
| H2 | P2−P1 IN-C / LAION | −0.28 / −0.13 | upper CI < 0 on both | separating the population is **not needed**: all-target is better than routed-known |
| H2 | P2−P5 IN-C / LAION | −0.25 / −0.09 | CI < 0 | as above |
| H4a/b | K2 pair net fraction (WC−CW) | +1.59 % / +0.74 % of pairs | > 0 | supported |
| H5a | M5−M7 IN-C, margin −0.50 | +0.07 | [−0.17, 0.37] | **non-inferior** |
| H5b | M5−M7 LAION, margin −0.50 | −0.18 | [−0.502, 0.11] | **not shown** (lower CI bound −0.502 < −0.50, borderline) |

The p-value floor 1e-4 is the bootstrap floor 1/B. There are only 5 or 6 clusters, so the CIs are coarse.

## Negative and important findings
- **E4.** P7 (true-unknown only, ORACLE) has the highest AUROC: 88.05 on IN-C and 68.36 on LAION-C. P6 (true-known
  only) has the lowest AUROC: 81.34 and 57.94.
  - So K2's detection gain comes from the target moments being "pulled" by the unknowns. A population closer to
    the known samples is not what helps.
  - P3 (routed-rejected) ≈ P1, and P4/P5 (random N matched) ≈ P1.
  - The routing contamination of P2 is 0.29 on IN-C and 0.46 on LAION.
- **E11.** C4 (EMA affine, the default) is the best. C3 (batch-only) loses 0.32 H on IN-C. Shrinkage λ < 1 is
  monotonically worse.
- **E9 ρ/eps.** Flat: eps has no effect, and ρ ∈ [0.7, 0.99] changes H by ≤ 0.1 on IN-C.
  - On LAION-C (test, exploratory) α_cls = 0.75 gives 36.35 vs 35.03 at the default 0.5. Following the rule, the
    default is not re-selected.
- **E12.**
  - Class fusion carries most of the gain: U10 = +2.74 H on IN-C.
  - Detection fusion adds +0.52 (U01).
  - Raw-score detection averaging is worse than the z-sum: 76.87 vs 77.69.
  - Raw-logit averaging gives the same argmax as log-prob averaging. This is mathematical, because they differ by a
    per-sample constant.
- **E6D.** The correlation between ‖μ_mix − μ_known‖ and ΔAUROC(K2) is −0.23 on IN-C and +0.43 on LAION-C. The sign
  is not consistent, so it is reported descriptively only.
- **E7 / H6.**
  - IN-C, worst ΔH(M5−M4): frost/places365 −0.20, fog/places365 −0.15, brightness/iNat −0.02.
  - IN-C, best: elastic/NINCO +2.20, glass/iNat +2.06, elastic/SSB +2.01.
  - LAION-C, worst: geometric_shapes on places365 −3.73, NINCO −3.24 and SSB −2.26.
  - LAION-C, best: glitched/textures +6.63.

## Files
In `PACE_FINAL/`:
- `01_main/`
- `02_factorial/factorial_ablation.csv` (conditional gains and interactions)
- `04_population/`
- `06_mechanistic/mechanism_diagnostics.csv` (exact pair transitions)
- `07_dataset/ood_corruption_breakdown.csv`
- `08_efficiency/branch_efficiency.csv` (B0, idle-GPU timing from Part 2)
- `09_sensitivity/`
- `11_calibration/`
- `12_fusion/`
- `paper_outputs/paired_statistical_tests_stage2.csv`

Per-sample scores before and after K2 are kept locally in `PACE_FINAL_EXPERIMENTS/predictions/` (npz, not committed).
