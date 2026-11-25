# Pilot: adaptation-divergence score (C1) and mixture-gated K2 (C2) for TRIADE

Frozen 2026-11-24 before any result of these arms was computed. CPU only, post-hoc on stored logits of the 3060 runs
(A0/P1, PO_LR, PO_LR_ALL, DINOv2-L lc); no GPU, no new forward pass. Labels only for offline evaluation.
Code: `research_integration/strong_method/diag/pilot_div_gk2.py`. Machine: RTX 3060 only (never mixed with 5080 numbers).

## Splits
- **Dev:** ImageNet-C sev 5, 6 OOD streams x 15 domains x seeds 1-3 (90 seed-averaged units).
- **Held-out:** LAION-C intensity 3, 6 OOD-L streams x 6 domains x seeds 1-3 (36 units). Run once, after the dev verdict is
  written; nothing (definitions, constants, criteria) changes after the dev run. Held-out is reported for all arms, but a
  claim is made only for a candidate that passed dev.

## Base and references
- **T** = TRIADE+DINOv2+K2 (exactly tables_part2): class (logsm K2(PO_LR) + logsm DINO)/2; score Z(lse K2(PO_LR_ALL)) + Z(lse DINO).
- **PACE** = F+K2+DINOv2: class as T; score Z(lse K2(PO_LR)) + Z(lse DINO).
- F, F+K2, DOCO+P1 as in tables_part2. Z = RunningZ (frozen, own state per arm and term). K2 = frozen EMA moment calibration.

## C1. Adaptation-divergence score (DIV)
Hypothesis: PO_LR adapts on routed-ID samples only, PO_LR_ALL on all samples; on known samples the two adapted branches
agree, on unknown samples PO_LR_ALL has been pulled towards them so the branches disagree.
- d_i = Jensen-Shannon divergence (nats) between softmax(K2(PO_LR)) and softmax(K2(PO_LR_ALL)) of sample i. Sign fixed a
  priori: known-ness = -d (never flipped after seeing data).
- **T+DIV**: class = T; score = Z(lse K2(PO_LR_ALL)) + Z(lse DINO) - Z(d). Equal weights, no tuning.
- Diagnostics (reported, never selected): standalone AUROC of -d, of argmax agreement, of -|lse K2(PO_LR_ALL) - lse K2(PO_LR)|.
- Extra cost: none (both branches already computed by TRIADE).

## C2. Mixture-gated K2 (GK2)
Problem (mechanism analysis F3): K2 standardises with moments of the whole batch, so its gain depends on the unknown
fraction (it should estimate the moments of the known population, which source statistics describe).
- Gate score per branch: g = Z(lse raw branch logits) + Z(lse DINO) (own RunningZ, causal).
- Online two-component 1-D Gaussian mixture on g: per batch one EM step started from the current parameters; parameters
  (pi_known, mu_k, var_k, mu_u, var_u) updated by EMA with momentum 0.9 (same as K2). Init on the first batch: upper / lower
  half. Known component = higher mean (components swapped if they cross). pi clipped to [0.02, 0.98], variances >= 1e-3.
- Batch moments of the K2 features are weighted by the known posterior w_i (fallback to unweighted if sum w < 1e-3);
  the rest of K2 is unchanged (EMA 0.9, mapping to source mean/std, all samples transformed).
- Arms: **F+GK2**, **PACE+GK2**, **T+GK2** (GK2 replaces K2 in both branches), **T+GK2+DIV** (C1 on GK2 outputs).
- Extra cost: one scalar EM step per batch (CPU).

## Unknown-fraction stress
Order-preserving subsampling of each domain to unknown fraction 0.10 / 0.25 / 0.50 / 0.75 (mechanism_factors.subsample, same
seeds). 0.50 = unmodified main protocol. The ViT-B adaptation saw the 1:1 stream; only post-hoc components see the new ratio.

## Pass criteria (dev; all conditions must hold)
**C1 passes** iff
- (a) mean standalone AUROC(-d) > 50 at ratio 0.50 (mechanism direction);
- (b) at 0.50, T+DIV - T: mean dH > 0 with two-sided Wilcoxon p < 0.05 over the 90 units, and mean dAUROC >= +0.30;
- (c) at 0.10, 0.25 and 0.75: mean dH(T+DIV - T) >= -0.10.

**C2 passes** iff
- (a) at 0.10: dAUROC(F+GK2 - F) >= 0 and > dAUROC(F+K2 - F);
- (b) unit H averaged over the four ratios: T+GK2 > T, Wilcoxon p < 0.05 over the 90 units;
- (c) at 0.50: mean dH(T+GK2 - T) >= -0.10.

**Held-out confirmation** (only for a dev-passing candidate): the same primary contrast (C1: dH at 0.50; C2: ratio-averaged
dH) > 0 with Wilcoxon p < 0.05 over the 36 LAION units. Otherwise reported as "not confirmed". Units are not fully
independent (consecutive domains of one stream); p-values are descriptive.
