# UDIR: label-free unknown-mean recentring (mu-only K2 with an independently selected mean population)

Frozen 2026-12-02, committed before any UDIR number was computed. CPU only, RTX 3060 stored logits, IN-C sev 5 (dev),
6 OOD streams x 15 domains x seeds 1-3, A3 protocol of PILOT_PACE_ABL.md (F trajectory fixed at r = 0.50; other ratios
by `sub_index`, same rng). Code: `research_integration/strong_method/diag/udir.py`. LAION-C and the RTX 5080 not touched.

## Motivation (from existing results)
PILOT_K2_MECH: the oracle unknown-population gain is carried by the MEAN (FK UN-mu +0.78 of UN-both +0.93 H, 85/90;
PACE +0.48 of +0.60); the sd from unknowns adds ~20%. Replacing the batch mean by the unknown mean is one constant
feature translation (= a per-class logit offset). CCMA stage 1 failed with weights selected by the CALIBRATED ViT score
itself (score-biased, self-referential). UDIR asks: can the mean population be chosen by a signal that is independent of
the calibrated ViT, namely the frozen DINOv2 energy?

## Calibrator (per batch of 64; EMA 0.9 on mu and sd separately exactly as K2; whole batch transformed)
mu_b = mean of f over a selected subset S_b; sd_b = std of f over the WHOLE batch (+1e-6);
f~ = (f - mu_ema) / sd_ema * sd_src + mu_src; logits f~ W^T + b. Class and score both from the calibrated logits (joint).

## Arms (subset S_b)
- **none**, **K-all** (S_b = whole batch = K2; gate).
- **O-UN32** (oracle ceiling, labels ON PURPOSE): up to 32 true unknowns drawn uniformly; all if fewer; whole batch if < 2.
- **D32** (PRIMARY): the 32 samples with the largest DINOv2 energy u_D = -lse(DINOv2 logits) in the batch.
- **D16**: same, 16 samples.
- **V32** (dependence control): the 32 largest u_V = -lse(raw, uncalibrated F logits).
- **R32** (information control): 32 samples drawn uniformly, label-blind.
Random draws seeded per (stream, seed, ratio, domain). Logged per arm and ratio: unknown share of S_b (precision).
PACE fusion as PILOT_PACE_ABL: class (logsm V + logsm D)/2, score Z(lse V) + Z(lse D), RunningZ. Configs PACE (primary), FK.

## Gate
none and K-all reproduce logs/pilot_pace_abl.json (A1 at r 0.50, A3 otherwise; PACE and FK ACC/AUROC/H) to 1e-6.

## Decision (PACE, primary arm D32 only; thresholds not moved after any number)
GO (to an RTX 5080 confirmatory spec, IN-C + LAION-C, 3 seeds) iff
  (a) r 0.50: D32 - K-all >= +0.30 H with >= 60/90 wins;
  (b) r 0.10: D32 - K-all >= -0.10 H;
  (c) r 0.50: D32 - R32 > 0 with >= 60/90 wins.
Otherwise NO-GO for UDIR; K2 stays. D16 / V32 are descriptive: if one of them passes while D32 fails, that is reported as
exploratory only and needs a new frozen spec before it can be claimed.
