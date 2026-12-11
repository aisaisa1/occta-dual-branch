# PILOT_TRIADE_FCLW: reliability-aware full-covariance recolouring for TRIADE branch A (frozen)

Date: 2026-12-11. Status: frozen together with its script and the companion diagnostic D-ROUTE, before either produced a
number. CPU replay of RTX 3060 stored logits; no GPU; no 3060 number goes into a paper. The user runs every command.

## Why (new hypothesis, formed after seeing data; stated openly)

PILOT_TRIADE_FC (bbfd377) was NO-GO: FC-300 - T on IN-C was -0.42 H, while FC-30k was +1.08 vs T and +1.10 vs PACE.
The log blamed "300 source samples are not enough". A source-only check on 2026-12-11 (no test data, no H) points to the
estimator instead. In 768 dimensions with 300 rows (n/p = 0.39), the covariance FC-300 used (0.9 S + 0.1 diag S) has
relative Frobenius error 1.079 against the 30k covariance, worse than the zero matrix (1.000). Its spectrum is distorted:
eigenvalue 10 is 1.94x too large, eigenvalues 300 and 500 are 0.21x and 0.27x. Ledoit-Wolf on the same 300 rows (sklearn,
data-driven intensity 0.757, no tuning) gives 0.606. The test-side estimate has the same issue, with an effective sample
size near 1.2k (EMA 0.9 over batches of 64) and a fixed 0.1 diagonal shrinkage.

Hypothesis H-LW: with well-conditioned covariance estimates, FC-300 recovers most of FC-30k's gain, so TRIADE does not need
a 30k source budget. Secondary hypothesis H-OT: once the estimates are uncertain, moving all the way back to the source
along an arbitrary whitening-colouring map is the wrong target. An optimal-transport map, stopped part-way along the
Bures-Wasserstein geodesic according to how reliable the test estimate is, is a better one.

Data honesty: every IN-C seed (1-3) and every LAION-C intensity-3 seed has now been seen by FC arms. This pilot therefore
decides on seen data and is not a held-out test. The only untouched data is LAION-C intensity 1. It is reserved for ONE
final test of the final TRIADE configuration (with LP and MLL2 if they pass), never for this component alone.

## Fixed design (no parameter is tuned; no dev stage)

Runs, class branch, score fusion, RunningZ and stream order are exactly as PILOT_TRIADE_FC. Class = argmax of
1/2 logsm K2(V) + 1/2 logsm D in every arm, so ACC is identical across arms. Score = Z(lse(logit(features))) + Z(lse D).

| Arm | score features of branch A |
|---|---|
| T, PACE | as PILOT_TRIADE_FC (recomputed; must match its JSON exactly) |
| FC-300, FC-30k | not recomputed; read from logs/pilot_triade_fc_*.json |
| FCLW-S | FC-300 map, but source covariance = Ledoit-Wolf on the same 300 rows; test side unchanged |
| **FCLW (decision)** | source Ledoit-Wolf (300 rows) + test side OAS; whitening-colouring map |
| FCLW-OT | same estimates as FCLW; Gaussian optimal-transport map, t = 1 |
| FCLW-GEO | same estimates; geodesic point t = 1 - rho_test (rho_test = OAS intensity of the batch) |

Definitions (p = 768, x = batch of K2(A) features, all float64):
- Source: the same 300 rows as FC-300 (numpy default_rng(0), no replacement, layer-12 CLS of
  E:/DOCO_SM/se/feats_train.npz). mu_s = mean; Sigma_s = sklearn.covariance.ledoit_wolf (assume_centered False).
- Test running statistics: identical EMA to EMAFC (batch 64, EMA 0.9 on mean and ddof-0 covariance, initialised on the
  first batch of the stream, carried across domains). Effective batches n_b = (sum w)^2 / sum w^2 over the EMA weights
  (recursion s1 = 0.9 s1 + 0.1, s2 = 0.81 s2 + 0.01, start 1, 1); n_eff = 64 n_b.
- OAS (Chen et al. 2010, sklearn's formula): mu = tr C / p, a = mean(C^2), rho = min(1, (a + mu^2) / ((n_eff + 1)(a - mu^2/p))),
  Sigma_t = (1 - rho) C + rho mu I.
- Whitening-colouring (FCLW, FCLW-S): f' = (x - m) (Sigma_s^1/2 Sigma_t^-1/2)^T + mu_s.
- OT map: T = Sigma_t^-1/2 (Sigma_t^1/2 Sigma_s Sigma_t^1/2)^1/2 Sigma_t^-1/2; f_OT = (x - m) T + mu_s.
- Geodesic: f_GEO = (1 - t) x + t f_OT with t = 1 - rho of the current batch.
- Matrix powers: sym_pow of pilot_fcr0 (source square roots ridge False, test-side powers ridge True, as EMAFC).

## Parity gates (else BLOCKED, no verdict)

- Q1: T and PACE ACC, AUROC and H equal the logs/pilot_triade_fc_*.json rows in every unit to 1e-9.
- Q2: ACC identical across all arms in every unit.
- Q3: labels of V, A and DINOv2 aligned in every unit (asserted).

## Units and statistics

- IN-C decision set: seeds 1-3, streams textures, inaturalist, sun, ssb_hard, ninco; unit = stream x domain averaged
  over the 3 seeds -> 75 units. CI95: cluster bootstrap over the 15 stream-seed clusters, B 10000, rng seed 0.
- LAION-C intensity 3: seeds 1-3, 6 streams, seed-mean unit -> 36 units, same bootstrap over 18 clusters.
- Places365 reported descriptively.

## Decision rule (FCLW)

GO if all hold:
- L1 (estimator is the cause): IN-C FCLW - FC-300 mean dH >= +0.50, CI95 lower > 0, wins >= 45/75.
- L2 (improves TRIADE): IN-C FCLW - T mean dH >= +0.50, CI95 lower > 0.
- L3 (justifies branch A): IN-C FCLW - PACE mean dH >= +0.30.
- L4 (LAION): FCLW - T mean dH >= 0 and FCLW - PACE mean dH >= +0.30.

Otherwise NO-GO. If L1 passes and L2 fails, the record is "the FC-300 failure was the estimator, but a 300-row budget is
still not enough". FC-30k cannot rescue a verdict.

Secondary (decided only if FCLW is GO): FCLW-OT or FCLW-GEO replaces FCLW as the configuration to port only if it beats
FCLW on IN-C by mean dH >= +0.30 with CI95 lower > 0 and does not lose on LAION (mean dH >= 0). If both qualify, the larger
IN-C mean dH wins.

Always reported: per-stream dAUROC / dH vs T, PACE and FC-300; near-OOD (ssb_hard, ninco) vs far-OOD; recovered fraction
(FCLW - T) / (FC-30k - T); mean rho_test and t; runtime.

If GO: port to T-M1 on the 5080 with the same frozen rule, then include in the single final LAION-C intensity-1 test.
Prior art to cite: Ledoit and Wolf (2004), Chen et al. OAS (2010), CORAL, TTT++/TTAC, Bures-Wasserstein / Gaussian OT
(Dowson and Landau 1982; Knott and Smith 1984), McCann interpolation.

## Companion diagnostic D-ROUTE (descriptive, no method change)

Question: is a frozen DINOv2 a cleaner routing signal than the adapting ViT itself, especially late in the stream?
If yes, "DINOv2 guides which samples update the ViT prompt" is worth a GPU spec. If no, the idea is dropped before any GPU.

- Data: IN-C seeds 1-3 and LAION-C seeds 1-3, all 6 streams, stored logits.
- Scores per sample: V = lse(raw PO_LR logits) (the adapting ViT's own energy), D = lse(DINOv2 logits),
  F = RunningZ(V) + RunningZ(D) (stream order, RunningZ as TRIADE).
- Purity per batch of 64: among the k highest-scoring samples, with k = number of known samples in the batch
  (identical k for every score), the fraction that is known. Batches without both known and unknown are skipped.
  Purity per domain = mean over batches. AUROC per domain also reported.
- Units: stream x domain seed-mean (IN-C 90, LAION 36); cluster bootstrap over stream-seed clusters, B 10000, rng 0.
- Rule: R1 IN-C purity(F) - purity(V) >= +2.0 pp with CI95 lower > 0; R2 LAION purity(F) - purity(V) >= 0.
  Both pass -> write a GPU spec for D-guided routing. This diagnostic is necessary, not sufficient: routing that uses
  D changes the adaptation itself, which only a GPU run can show.
- Also reported: purity(D) - purity(V), and the trend over domain index (first 5 vs last 5 domains of IN-C).

## Output

`logs/pilot_triade_fclw.md`, `logs/pilot_triade_fclw_<bench>_s<seed>.json`; `logs/diag_route.md`, `logs/diag_route.json`.
