# PILOT_TRIADE_FC: full-covariance recolouring as TRIADE's detection branch, on untouched data (frozen)

Date: 2026-12-10. Status: frozen before the script was written to run on any decision unit. CPU replay, RTX 3060 stored
logits; no GPU, no 3060 number goes into a paper (5080 rerun required for any paper number).

## Why (new hypothesis, formed after seeing data; stated openly)

Analysis of TRIADE on the 5080 (2026-12-10) found the second branch A (PO_LR_ALL) nearly redundant:
TRIADE+DINOv2+K2 - F+K2+DINOv2 (= PACE) +0.07 H IN-C, +0.18 LAION at 1.82x runtime; after MLL2 (SM13 CSV)
T-M1 - PACE-MLL2 -0.05 H IN-C, -0.18 LAION; losses concentrated on near-OOD (SSB-Hard, NINCO) and elastic / glass blur.
Mechanism record (d26-d34, d30/d31, K2_MECH): A and K2 both act through a diagonal / mean-shift read-out of energy.
FCR-0c (seed 1 IN-C, NO-GO on wins 57/90) showed a causal, label-free, source-target full-covariance recolouring of K2(A)
giving +2.18 AUROC / +1.01 H, entirely off-diagonal (diag control -0.02), large on SSB-Hard (+8.32) and NINCO (+3.62).
The hypothesis "FCR makes branch A complementary to V+K2 (off-diagonal, near-OOD)" was formed AFTER seeing FCR-0c's
per-stream numbers on seed 1. It is therefore tested only on data FCR has not touched: ImageNet-C seeds 2-3 and LAION-C
(intensity 3) seeds 1-3. Seed 1 IN-C and Places365 are reported descriptively only.

## Fixed design (no parameter is tuned)

- Runs: E:/DOCO_SM/runs/{main, seed2, seed3} (IN-C, 15 domains) and {L_main, seed2_laion, seed3_laion} (LAION-C, 6
  domains); arms PO_LR (V) and PO_LR_ALL (A); DINOv2-L logits E:/DOCO_DB_3060/dinov2_l14_lc/{imagenet_c, laion_c}.
- Class (identical in every arm): argmax of 1/2 logsm K2(V) + 1/2 logsm D. MLL2 runs do not exist on the 3060, so the
  class branch is PO_LR (TRIADE without MLL2). FC only changes the score; MLL2 only changes the class branch.
- Score: Z(lse(score features)) + Z(lse D), RunningZ per stream, carried across domains (as FCR-0c).

| Arm | score features |
|---|---|
| T (base, TRIADE+DINOv2+K2) | K2(A) |
| PACE (comparator) | K2(V) |
| FC-300 (decision) | EMAFC(K2(A)), target from 300 source-train CLS |
| FC-DIAG-300 (control) | per-dimension version of FC-300 (EMADiag of FCR-0c) |
| FC-30k (reference only) | EMAFC(K2(A)), target from all 30,000 train CLS (= FCR-0c A-TRAIN) |

- Estimator EMAFC exactly as FCR-0b/0c (batch 64, ddof 0, EMA 0.9 on mean and covariance, initialised on the first batch
  of the stream, carried across domains, shrinkage 0.9 C + 0.1 diag C).
- Source budget: DOCO uses 300 source samples. FC-300 target = 300 rows of E:/DOCO_SM/se/feats_train.npz (layer-12 CLS)
  drawn once with numpy default_rng(0) without replacement; mu_t = mean, C_t = 0.9 cov + 0.1 diag(cov) (same shrinkage
  as the estimator; makes the rank-299 covariance full rank). FC-30k uses the unshrunk 30k covariance, as FCR-0c.

## Parity gates (else BLOCKED, no verdict)

- P1: seed 1 IN-C base T ACC 71.16 / AUROC 86.90 (FCR-0c base) to 0.01.
- P2: ACC identical across all arms in every unit (only the score changes).
- P3: labels of V, A and DINOv2 logits aligned in every unit (asserted).

## Units and statistics

- IN-C decision set: seeds 2 and 3, streams textures, inaturalist, sun, ssb_hard, ninco (Places365 = dev, excluded);
  unit = stream x domain averaged over the 2 seeds -> 75 units. CI95: cluster bootstrap over the 10 stream-seed clusters,
  B 10000, rng seed 0.
- LAION-C: seeds 1-3, 6 streams, unit = stream x domain seed-mean -> 36 units.

## Decision rule (FC-300)

GO if all hold:
- G1 (improves TRIADE): IN-C FC-300 - T mean dH >= +0.50, CI95 lower > 0, wins >= 45/75.
- G2 (justifies branch A): IN-C FC-300 - PACE mean dH >= +0.30.
- G3 (LAION): FC-300 - T mean dH >= -0.10 and FC-300 - PACE mean dH >= 0.
- G4 (off-diagonal): IN-C FC-300 - FC-DIAG-300 mean dAUROC >= +0.50.

Otherwise NO-GO. If G1 passes and G2 fails, the record is "FC improves TRIADE but branch A is still not worth its cost".
FC-30k cannot rescue a verdict. Reported whatever the verdict: per stream dH / dAUROC for every arm vs T and PACE, seed 1 and
Places365 descriptively, near-OOD (ssb_hard, ninco) vs far-OOD split, runtime.

If GO: next is a 5080 replay on T-M1 (MLL2 class) with the same frozen rule, then the unknown-ratio check, then (only if
the causal estimate is the bottleneck) an adaptation-time covariance-alignment loss for branch A under a new spec.
Prior art to cite: TTT++/TTAC, CAFA, TCA (ICML 2025), CORAL.

## Output

`logs/pilot_triade_fc.md`, `logs/pilot_triade_fc.json` (per unit), `logs/pilot_triade_fc.err`.
