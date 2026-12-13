# Identification: full-covariance recolouring (FCR) of the TRIADE class feature, stage 0b

Frozen 2026-12-09, committed before any number of this study was computed. CPU only, RTX 3060 stored IN-C logits,
seed 1 (identification only; never a paper number). Code: `research_integration/strong_method/diag/pilot_fcr0.py`.

## Origin
PILOT_DSA0 (NO-GO) found, in a descriptive arm, that recolouring the whole 768-d K2 class feature to the clean-source
covariance with knowns-only whole-domain statistics (oracle population) gives T +0.78 ACC (90/90), TK +1.45, while every
32/64-d subspace gives 0. Q1 there: corruption inflates feature variance (blur = spread). Open questions, answered here:
(1) does it survive a LABEL-FREE population (all samples, unknowns included)? (2) does it survive CAUSAL estimation
(EMA over batches, shrinkage)? (3) what does it do to detection if also applied to branch A?

## Data and base
As PILOT_DSA0, seed 1 only (tag main), 6 streams x 15 domains = 90 units. Base T = TRIADE class (logsm K2(V) + logsm D)/2,
score Z(lse K2(A)) + Z(lse D). Target (mu_t, C_t) = mean / covariance of all cached clean source features (fixed).
Operator on a feature f: f' = (f - m) A^T + mu_t, A = C_t^{1/2} C^{-1/2}, C ridge 1e-6 tr/768.

## Arms
- base
- O-FULL: (m, C) = knowns of the domain, whole domain (reproduces the DSA0 arm on seed 1).
- MIX-FULL: (m, C) = all samples of the domain, whole domain (label-free population, non-causal).
- MIX-EMA: causal, label-free: per batch of 64, batch mean / covariance (ddof 0) of all samples, EMA 0.9 on m and C
  (initialised from the first batch of the stream, carried over domains), shrinkage C_s = 0.9 C + 0.1 diag(C);
  state updated with the batch BEFORE it is mapped (K2 convention). Applied to branch V only.
- MIX-EMA-VA: MIX-EMA applied to V and, with its own state, to A (detection score uses the recoloured A).

## Decision (on T, 90 units, unit = (stream, domain), seed 1)
**GO** to a stage-1 method design (5080 confirmation, separate frozen spec) iff:
- (a) MIX-EMA: dACC >= +0.40 with >= 60/90 wins, and
- (b) MIX-EMA: dH >= +0.25 (AUROC unchanged by construction for V-only).
Otherwise NO-GO; reported. O-FULL, MIX-FULL and MIX-EMA-VA (incl. its dAUROC) are descriptive.

## Caveats stated now
- The target covariance uses clean ImageNet val features (the clean originals of the knowns) as a source proxy; a method
  needs a source-train covariance (a 768x768 estimate needs well over 768 source images; the 300-image K2 bank is not
  enough) -> to be specified in stage 1.
- 3060 logits, one seed: direction only.

## Outputs
logs/pilot_fcr0.md, logs/pilot_fcr0.json.
