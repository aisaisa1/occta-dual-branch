# Identification: three-source detection score for TRIADE (DET3)

Frozen 2026-11-26, committed before any number of this study was computed. CPU only, RTX 3060 stored logits, no GPU.
Code: `research_integration/strong_method/diag/pilot_det3_id.py`. Labels only for evaluation.

## Idea
TRIADE scores unknowns with Z(lse A) + Z(lse D) (A = K2(PO_LR_ALL), D = DINOv2-L lc). PACE uses Z(lse V) + Z(lse D)
(V = K2(PO_LR)). V and A are differently adapted prompts, so their energies may carry partly independent detection
evidence. DET3 = Z(lse V) + Z(lse A) + Z(lse D), equal weights (no tuning). Class prediction unchanged
(TRIADE: (logsm V + logsm D)/2), so ACC is identical in every arm and only AUROC (hence H) moves.

## Arms (each with its own RunningZ instances, as tables_part2; K2 per branch carried across domains)
- T2  = TRIADE score  Z(lse A) + Z(lse D)                 (reference)
- P2  = PACE score    Z(lse V) + Z(lse D)                 (descriptive)
- DET3 = Z(lse V) + Z(lse A) + Z(lse D)
- VA  = Z(lse V) + Z(lse A), no DINOv2                    (descriptive)
Also reported: Pearson correlation of the z-scored energies (V vs A, V vs D, A vs D) per domain, mean.

## Dev (decision): IN-C sev 5, 6 streams x 15 domains x seeds 1-3 (main/seed2/seed3), ratio 0.50, 90 units (seed mean)
GO iff DET3 - T2 >= +0.30 H (mean over 90 units) with >= 60 / 90 wins. Otherwise NO-GO and LAION is not evaluated.

## Confirmation (only if dev GO): LAION-C intensity 3, 6 streams x 6 domains x seeds 1-3 (L_main/seed2_laion/
seed3_laion), 36 units. CONFIRMED iff DET3 - T2 mean dH > 0 with >= 20 / 36 wins. Reported either way once run.
Everything else is descriptive.
