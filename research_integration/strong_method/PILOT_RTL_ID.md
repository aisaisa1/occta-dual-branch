# Identification: online test-time linear score recalibration for TRIADE and PACE (R1 / RTL)

Frozen 2026-11-29, committed before any number of this study was computed. CPU only, RTX 3060 stored logits, no GPU.
Code: `research_integration/strong_method/diag/pilot_rtl_id.py`. Labels only for evaluation.

## Idea (inspired by Fan et al., CVPR 2024, "Test-Time Linear OOD Detection"; our own online variant, not a reproduction)
Base OOD scores (energy) are noisy functions of the feature vector; their component that is linear in the features is the
reliable part. Replace the energy e = lse(L) of a ViT branch by its online ridge projection on the K2-calibrated feature
f~ (768-d, the vector whose logits are L = f~ W^T + b):
  s_hat = (f~ - mu_f)^T w + mu_e,   w = (C_ff + lam I)^-1 C_fe
Sufficient statistics (mean of f~, mean of e, C_ff, C_fe) are exponentially weighted per batch of 64 with rho = 0.99
(same EMA constant as RunningZ), initialised from the first batch, carried across domains within a stream, updated with
the current batch BEFORE it is scored (same causal convention as K2). lam = 1e-3 * trace(C_ff) / 768. Nothing is tuned:
these three constants are fixed here and never changed.
Class prediction is unchanged in every arm, so ACC is identical within a system and only AUROC (hence H) moves.

## Systems and arms (each arm owns its K2 and RunningZ instances, as pilot_det3_id.py)
V = K2(PO_LR), A = K2(PO_LR_ALL), D = DINOv2-L lc logits. Class (both systems) = (logsm V + logsm D) / 2.
- T   = TRIADE+K2+DINO score  Z(lse A) + Z(lse D)                     (reference, TRIADE)
- T-R = Z(s_hat A) + Z(lse D)                                          (R1 applied to TRIADE)
- P   = PACE score            Z(lse V) + Z(lse D)                     (reference, PACE)
- P-R = Z(s_hat V) + Z(lse D)                                          (R1 applied to PACE)
Descriptive only: Pearson r between s_hat and lse per domain; R2 of the ridge fit; no-DINOv2 arms lse A vs s_hat A.

## Dev (decision): IN-C sev 5, 6 streams x 15 domains x seeds 1-3 (main / seed2 / seed3), ratio 0.50, 90 units (seed mean)
Two pre-registered decisions, each judged on its own:
- R1-TRIADE GO iff (T-R) - T >= +0.30 H (mean over 90 units) with >= 60 / 90 wins.
- R1-PACE   GO iff (P-R) - P >= +0.30 H with >= 60 / 90 wins.
A NO-GO system is not evaluated on LAION-C.

## Confirmation (only for a dev-GO system): LAION-C intensity 3, 6 streams x 6 domains x seeds 1-3
(L_main / seed2_laion / seed3_laion), 36 units. CONFIRMED iff the same contrast has mean dH > 0 with >= 20 / 36 wins.
Reported either way once run.

## Not in scope
R2 (composition-adaptive K2) is withdrawn before any spec: its premise (K2 hurts at a low unknown ratio) came from the
3060 A3 fixed-trajectory replay and is contradicted by the 5080 E5A native-ratio runs (F+K2 - F dH +0.74 at r 0.10,
+0.83 at r 0.25, CI > 0; TIER2_REPORT.md, setup-5080 ee6abb4).
