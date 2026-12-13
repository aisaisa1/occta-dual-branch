# Identification: Discriminative-Subspace Alignment (DSA), stage 0 (oracle ceiling + mechanism)

Frozen 2026-12-09, committed before any number of this study was computed. CPU only. RTX 3060 stored IN-C logits
(identification only, as PILOT_CK2_ID; never a paper number; a positive stage 1 is re-run on the 5080).
Code: `research_integration/strong_method/diag/pilot_dsa0.py`. Labels used ON PURPOSE (ceiling, never a method).

## Hypothesis
Blurred class boundaries under corruption are a change of the feature distribution along the directions that separate
semantically neighbouring classes (W_i - W_j), which per-dimension moment matching (K2, DOCO loss) does not target.
Recolouring the batch in that subspace (full covariance, not per-dimension) towards the clean source should raise ACC.
Prior evidence that motivates it: CK2 oracle class/group mean corrections reach at most +0.40 ACC (k-sweep);
SM12 MLL2 adaptation-time alignment +0.91 ACC; 57% of IN-C both-wrong knowns have the true class in the fused top-5.

## Critique stated before any number (each addressed by an arm or a measurement)
1. The neighbour-difference directions may not be low-dimensional -> Q0 spectrum; controls RND (random subspace) and
   WPC (top PCs of W itself, no neighbour structure).
2. "Variance shrinks in S" may be false -> Q1 measures it (descriptive); the decision rests on the ceiling.
3. One linear map for all samples is still class-agnostic (K2 is one and gives ACC +0.08) -> O-DIAG (diagonal in S).
4. A 32x32 covariance from a 64-sample batch is noisy -> stage 0 uses whole-domain statistics (ceiling); m = 16 arm;
   a stage 1 must use EMA / shrinkage.
5. Label-free statistics mix in unknowns -> MIX arm (all samples, no labels) must not hurt.
6. A post-hoc ceiling may under-estimate an adaptation-time loss (MLL2 > CK2 oracle) -> accepted risk of a false NO-GO.
7. Novelty: covariance alignment (CORAL, whitening TTA) exists; a literature check precedes any claim.

## Data
- IN-C sev 5, 6 OOD streams x 15 domains x seeds 1-3 (main / seed2 / seed3), r 0.50; branches PO_LR (TRIADE class
  branch) and PO_LR_ALL (score branch) from E:/DOCO_SM/runs; DINOv2-L lc logits E:/DOCO_DB_3060/dinov2_l14_lc.
- Features f = (L - b) W^+; global K2 = final_tables_k2.K2 (continual per stream), as in TRIADE.
- Clean source features: E:/DOCO_SM/ck2/clean_logits.npz (PILOT_CK2_ID; source ViT on the clean val originals).
  Target statistics (mu_t, C_t) = mean / covariance of ALL cached clean features (fixed, source-side, unit-independent).

## Subspaces (from the frozen head only)
- Neighbour pairs: for each class i the 5 nearest rows by cosine of L2-normalised W (self excluded); directions
  u = (W_i - W_j) / ||W_i - W_j||; S_m = top-m right singular vectors of the stacked u (uncentred SVD).
- m = 32 primary; 16 and 64 secondary. RND32: 5 random orthonormal 32-d subspaces (default_rng(0..4)), result averaged.
  WPC32: top-32 PCs of the centred rows of W.

## Operator (applied to the K2 feature of the class branch V only; detection unchanged by construction)
z = f U (n x m); z' = (z - mu_c) A^T + mu_t, A = C_t^{1/2} C_c^{-1/2} (symmetric square roots, ridge 1e-6 * tr/m on C_c);
f' = f + (z' - z) U^T; logits W f' + b. O-DIAG32: A diagonal (per-coordinate std ratio in S).
Corrupted statistics (mu_c, C_c) per unit: O-* arms = knowns of the unit (oracle population); MIX-* = all samples of the
unit (label-free population). O-FULL: the same recolouring in the full 768-d space (ridge as above).

## Arms
base, O-DSA32 (primary), O-DSA16, O-DSA64, O-DIAG32, O-RND32, O-WPC32, O-FULL, MIX-DSA32.

## Q0 (descriptive): spectrum
Energy share of the top 16 / 32 / 64 / 128 singular values of the neighbour directions; principal angles S32 vs WPC32.

## Q1 (descriptive): where the corruption damage lies
Per unit (seed 1), knowns, d = f_K2(V) - f_clean of the same image:
share of ||d||^2 in S32 vs the dimension share 32/768; variance ratio tr Cov_S(f_K2) / tr Cov_S(f_clean) and the same
in the orthogonal complement; Spearman across the 15 corruptions between (ratio in S / ratio outside S) and the ACC loss
(clean source top-1 of the same images minus TK ACC).

## Q2 (decision): oracle ceiling, unit = (stream, domain), seed mean, 90 units
Configs: TK = ViT class branch only (argmax K2(V) logits); T = TRIADE class (logsm K2(V) + logsm DINOv2)/2.
dACC = arm - base on knowns. dH reported with T's own AUROC (score Z(lse K2(A)) + Z(lse D), unchanged by the arms).
**GO** to a stage-1 design iff on T all three hold:
- (a) dACC(O-DSA32) >= +0.50 with >= 60/90 wins;
- (b) dACC(O-DSA32) - dACC(O-RND32) >= +0.30 (the head-derived subspace matters);
- (c) dACC(MIX-DSA32) >= 0.00 (label-free population does not hurt).
(a)+(b) without (c): "oracle-only" -> NO-GO for stage 1 as specified; reported. Otherwise NO-GO; DSA closed.
Everything else (TK, O-DIAG, O-WPC, O-FULL, m 16 / 64, Q0, Q1) is descriptive.

## Outputs
logs/pilot_dsa0.md, logs/pilot_dsa0.json.
