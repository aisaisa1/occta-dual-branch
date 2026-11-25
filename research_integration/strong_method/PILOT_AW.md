# Pilot C3: reliability-adaptive DINOv2 fusion weights (AW)

Frozen 2026-11-24, committed before any run of these arms (including smoke). CPU only, post-hoc on stored 3060 logits
(A0/P1, PO_LR, PO_LR_ALL, DINOv2-L lc); no GPU, no new forward pass. Labels only for offline evaluation.
Code: `research_integration/strong_method/diag/pilot_aw.py`. Machine: RTX 3060 only.

## Motivation (mechanism analysis, logs/mechanism_factors_3060.md)
The fixed 50/50 fusion with frozen DINOv2-L is corruption-unstable: IN-C glass_blur -0.82 H and elastic_transform +0.58 H
(other corruptions +2 to +6); LAION mosaic -12.1, sticker -7.0, vertical_lines -6.7 H. When a corruption breaks one
branch, the fusion should lean on the other branch, without labels and without tuned constants.

## Method (label-free, parameter-free; per batch of 64, causal)
- **Classification weight:** H_b = mean normalised predictive entropy (entropy / log 1000) of branch b in the batch
  (ViT branch = K2-calibrated logits, DINO branch = DINOv2-L logits). Batch weight w_b = (1/H_b) / sum_b (1/H_b), smoothed by
  EMA momentum 0.9 (K2's convention; first batch initialises). Class log-score = w_V logsm(ViT) + w_D logsm(DINO).
- **Detection weight:** each branch's energy is z-scored by its RunningZ as now. Separability eta_b = Otsu between-class
  variance / total variance of the branch's z-scores in the batch (in [0, 1]; a branch whose scores are no longer bimodal
  loses weight). EMA 0.9. Score = 2 (eta_V z_V + eta_D z_D) / (eta_V + eta_D), so equal eta reproduces the current fusion.
- Extra cost: per batch two entropies and two 64-point Otsu scans (CPU, negligible).

## Arms
- **PACE** = F+K2+DINOv2 (tables_part2). **PACE+AW** (both weights), ablations **PACE+AWcls**, **PACE+AWdet** (reported only).
- **T** = TRIADE+DINOv2+K2 (score from K2(PO_LR_ALL)). **T+AW** (both weights; class weights identical to PACE+AW).
- References: DOCO+P1, F+K2, DINOv2-L. Diagnostic: mean DINO weight (cls and det) per corruption.

## Splits
- **Dev:** ImageNet-C, 6 streams x 15 domains x seeds 1-3 (90 seed-mean units); unknown fraction 0.10/0.25/0.50/0.75
  (mechanism_factors.subsample, same seeds; 0.50 = main protocol; ViT adaptation fixed at 1:1).
- **Semi-held-out:** LAION-C 3060 (36 units). The fusion instability on LAION was SEEN in the mechanism analysis, the method
  was not tuned on it (it has no tuned constant); stated wherever these numbers are used.
- **Replication:** the same script on the 5080 IN-C and LAION outputs when Part 2 is complete (separate report).

## Pass criteria (dev, ratio 0.50 unless stated; per base X in {PACE, T}; Bonferroni over the two bases)
X+AW passes iff
- (a) mean dH(X+AW - X) > 0 with two-sided Wilcoxon p < 0.025 over 90 units;
- (b) on the pre-specified fusion-harmed domains {04_glass_blur, 12_elastic_transform} (12 units): mean dH > 0;
- (c) at 0.10, 0.25 and 0.75: mean dH >= -0.10.
**Semi-held-out confirmation** (only for a dev-passing base): dH > 0 with Wilcoxon p < 0.05 over 36 units, and mean dH > 0 on
the pre-specified LAION harmed corruptions {00_mosaic, 01_vertical_lines, 05_sticker} (18 units).
p-values are descriptive (consecutive domains of a stream are not independent).

## Amendment A1 (2026-11-24, user decision, recorded while the dev run was in progress and before any output was read)
Focus on TRIADE only. The sole confirmatory base is **T** (T+AW − T); PACE, PACE+AW, PACE+AWcls and PACE+AWdet are reported
descriptively only (no verdict, no claim). The dev threshold stays p < 0.025 (not relaxed); criteria (b), (c) and the
semi-held-out rule are unchanged. The verdict lines for PACE printed by the script are superseded by this amendment.
