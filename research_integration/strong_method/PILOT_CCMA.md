# CCMA: Composition-Controlled Moment Alignment (stages 0 and 1)

Frozen 2026-12-02, committed before any CCMA number was computed. CPU only, RTX 3060 stored logits, IN-C sev 5 (dev),
6 OOD streams x 15 domains x seeds 1-3. Protocol of PILOT_PACE_ABL.md A3: the F (PO_LR) trajectory is fixed at r = 0.50;
for r != 0.50 the stream is subsampled with `pilot_pace_abl.sub_index` (same rng), then calibration and fusion are re-run.
Code: `research_integration/strong_method/diag/ccma.py`. LAION-C and the RTX 5080 are not touched here.

## Motivation (from existing results)
K2 = per-dimension standardisation of the reconstructed CLS feature with batch moments (EMA 0.9), recoloured with the
source moments. Its detection gain depends on the unknown share of the moments (E4 P6 < P2 < P1 < P3 < P7; A3 K2 - none
-0.19 H at r 0.10, +0.71 at r 0.90). CCMA controls that share explicitly.

## Method
Per batch (64), sample weights from p_i = P(unknown | sample i), mean p = pbar:
  w_i = q* / pbar * p_i + (1 - q*) / (1 - pbar) * (1 - p_i),  optional cap w_i <= w_max
  mu = sum w f / sum w;  var = sum w (f - mu)^2 / sum w;  n_eff = (sum w)^2 / sum w^2
  var~ = (n_eff var + kappa sd_src^2) / (n_eff + kappa);  sd = sqrt(var~) + 1e-6
  EMA 0.9 on mu and sd exactly as K2; transform applied to the WHOLE batch: (f - mu_ema) / sd_ema * sd_src + mu_src.
If pbar = 0 or pbar = 1 in a batch: uniform weights (= K2) for that batch (counted as fallback).
q* = pbar (and kappa = 0) gives K2 exactly.
Two uses: **joint** (CCMA logits for class and score) and **det** (class from K2, score from CCMA).
PACE fusion as PILOT_PACE_ABL: class (logsm V + logsm D)/2, score Z(lse V) + Z(lse D), RunningZ.

## Stage 0: oracle ceiling (labels used ON PURPOSE; not a method)
p_i = 1 for true unknowns, 0 for knowns. No cap. Grid q* in {0.50, 0.75, 1.00} x kappa in {0, 32} x {joint, det}
(12 arms) at r in {0.10, 0.25, 0.50, 0.75, 0.90}, plus none and K-all. Configs PACE (primary) and FK.
**Gate:** none and K-all reproduce logs/pilot_pace_abl.json (A1/A3, PACE and FK, ACC/AUROC/H) to 1e-6; else stop.
Report per r and arm: ACC, AUROC, H, dH vs K-all (wins / 90, Wilcoxon p), realised unknown share of the weights, n_eff,
fallback batches.
**Stage 0 GO** (to stage 1) iff, on PACE, the in-sample best arm A* (max mean H over the 5 ratios) has
  (a) dH vs K-all >= +0.30 with >= 60/90 wins at r 0.10, AND (b) the same at r 0.50, AND (c) mean dH >= 0 at every r.
Otherwise NO-GO: CCMA is closed even as an oracle; reported as such.

## Stage 1: label-free (run only after a stage-0 GO; rule fixed now)
p_i from a 2-component 1-D Gaussian mixture on u = -lse(V calibrated with the CCMA state BEFORE this batch), fitted on a
FIFO of the last 512 u values (past and current batch), component with larger mean = unknown; w_max = 5. q*, kappa and
joint/det taken from A* (no re-tuning). Dev arms at r in {0.10, 0.25, 0.50, 0.75, 0.90}: K-all, CCMA-LF, and CCMA-LF with
p_i replaced by a random permutation within the batch (control: weighting without information).
**Stage 1 GO** (to the RTX 5080 confirmatory spec, IN-C + LAION-C, 3 seeds) iff on PACE:
  (a) r 0.50: CCMA-LF - K-all >= +0.30 H with >= 60/90 wins;
  (b) r 0.10: CCMA-LF - K-all >= -0.10 H;
  (c) CCMA-LF - permuted control > 0 with >= 60/90 wins at r 0.50.
Otherwise NO-GO; K2 stays the PACE calibration. Thresholds are not moved after any number.
