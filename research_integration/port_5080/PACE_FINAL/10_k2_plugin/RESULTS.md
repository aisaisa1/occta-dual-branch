# PART 10 (A10): K2 as an output plug-in on native OCTTA methods (RTX 5080)

B1 = IN-C sev 5 (6 OOD streams × 15 domains = 90 units), B2 = LAION-C intensity 3 (6 × 6 = 36 units), seed 1.
Native runs through the read-only wrapper `k2_plugin/run_native_logits.py` (wrapper gate: native vs wrapped log lines
identical on ostta / Places365 / gaussian_noise, `wrapper_gate.json`). K2 = `posthoc.K2G` replayed on the dumped
logits (state reset at stream start, continual over domains, batches of 64 in native order). Primary source moments =
A0-matched (`source_moments_report.md`); the transported 3060 DOCO statistics are a sensitivity row. ΔX = M+K2 − M,
mean over units; CI95 = cluster bootstrap over the 6 streams (`analysis.boot`). B3 (IN-C seeds 2-3) is reported below; it
does not enter the §6 rule.

## Validity (validity_checks.md)

G-parity PASS (K2G on our F logits reproduces 01_main M2 per-domain H, max |Δ| 0.0). ostta, eataunient, doco: head
equals the source head at start and is unchanged after every stream (only LayerNorm / prompts adapt), G-lin max relative
residual ≤ 1.6e-7, native score = −entropy(logits) (G-score), native metrics recomputed from the dump within 4e-8, sample
ids identical across methods. STAMP: BLOCKED from code (output = mean softmax over views, stamp.py:186-217), not run.

## Main table (M+K2, A0-matched moments)

| method | bench | score | H (M) | H (M+K2) | ΔH [CI95] | ΔACC | ΔAUROC | wins |
|---|---|---|---|---|---|---|---|---|
| ostta | IN-C | energy | 61.00 | 63.85 | +2.85 [+0.75, +4.95] | +1.21 | +5.89 | 73/90 |
| ostta | IN-C | native | 62.22 | 65.99 | +3.77 [+2.61, +5.03] | +1.21 | +8.16 | 90/90 |
| ostta | LAION-C | energy | 11.99 | 17.27 | +5.29 [+4.47, +6.04] | +2.89 | +10.23 | 36/36 |
| ostta | LAION-C | native | 12.11 | 17.27 | +5.16 [+4.54, +5.82] | +2.89 | +8.68 | 36/36 |
| eataunient | IN-C | energy | 67.24 | 66.64 | −0.60 [−1.98, +0.65] | +0.61 | −1.97 | 43/90 |
| eataunient | IN-C | native | 66.85 | 68.70 | +1.85 [+1.42, +2.32] | +0.61 | +4.02 | 89/90 |
| eataunient | LAION-C | energy | 26.42 | 27.49 | +1.07 [+0.66, +1.53] | +0.83 | +2.63 | 30/36 |
| eataunient | LAION-C | native | 26.36 | 28.01 | +1.65 [+1.32, +1.98] | +0.83 | +5.34 | 34/36 |
| doco | IN-C | energy | 71.78 | 72.27 | +0.49 [+0.36, +0.61] | +0.06 | +1.22 | 90/90 |
| doco | IN-C | native | 71.29 | 71.84 | +0.55 [+0.40, +0.70] | +0.06 | +1.32 | 89/90 |
| doco | LAION-C | energy | 29.25 | 29.63 | +0.38 [+0.29, +0.48] | +0.12 | +1.47 | 30/36 |
| doco | LAION-C | native | 28.94 | 29.29 | +0.35 [+0.26, +0.43] | +0.12 | +1.22 | 30/36 |

Sensitivity (3060 statistics): same sign everywhere except eataunient IN-C energy, which becomes +0.65 [−0.10, +1.36]
(66/90). Full rows: `k2_plugin_summary.csv`; per unit `k2_plugin_per_domain.csv`; mechanism `k2_plugin_mechanism.csv`.

## Decision (§6, fixed in A10 before any number)

- (a) IN-C energy ΔH > 0 with CI lower bound > 0: ostta, doco (2 of 3; all-but-one allowed) → met.
- (b) LAION-C energy mean ΔH > 0: ostta, eataunient, doco (3 of 3) → met.
- (c) no valid method loses > 0.5 H with its native score: none → met.

**Claim G: SUPPORTED** (`DECISION.json`). Caveat stated with the claim: for EATA-UniEnt on IN-C the energy-score gain
is not significant (−0.60, CI spans 0, 43/90 wins) although its native-score gain is +1.85 (89/90). Single seed.
Figure: `fig_k2_plugin.pdf/png`.

## B3: IN-C seeds 2 and 3 (outside the §6 rule; seed stability)

| method | score | seed 1 ΔH | seed 2 ΔH [CI95] (wins) | seed 3 ΔH [CI95] (wins) |
|---|---|---|---|---|
| ostta | energy | +2.85 | +3.00 [+0.93, +5.13] (73/90) | +3.00 [+0.90, +5.08] (75/90) |
| ostta | native | +3.77 | +3.88 [+2.69, +5.22] (90/90) | +3.88 [+2.74, +5.16] (90/90) |
| eataunient | energy | −0.60 | −1.31 [−2.97, +0.32] (40/90) | −0.84 [−2.32, +0.56] (39/90) |
| eataunient | native | +1.85 | +1.69 [+1.18, +2.21] (86/90) | +1.81 [+1.38, +2.25] (88/90) |
| doco | energy | +0.49 | +0.42 [+0.24, +0.62] (84/90) | +0.70 [+0.54, +0.84] (90/90) |
| doco | native | +0.55 | +0.44 [+0.24, +0.65] (83/90) | +0.73 [+0.59, +0.88] (90/90) |

The seed-1 pattern holds at seeds 2 and 3: ostta and doco positive with CI lower bound > 0 on both scores;
EATA-UniEnt positive with its native score and negative, not significant, with the energy score at every seed
(always fewer than half the units won). B1/B2 rows were recomputed with B3 present and are unchanged (max |Δ| 3e-14).
