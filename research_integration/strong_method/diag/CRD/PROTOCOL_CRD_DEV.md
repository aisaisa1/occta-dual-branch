# PROTOCOL CRD-DEV: Compensation Response Discrepancy as OOD score (frozen 2026-11-23, before any computation)

## Hypothesis
Known samples barely react to all-sample compensation, unknown samples react strongly (CONFLICT_DIAG mechanism:
energy known 8.77 -> 8.76, unknown 7.98 -> 7.54). Hence the discrepancy between the FILTERED-compensated branch c
(PO_LR) and the ALL-compensated branch d (PO_LR_ALL) on the same sample is an OOD signal that a single branch or a
FILTERED+FILTERED ensemble cannot produce.

## Data (existing 3060 outputs only; CPU; no GPU, no new adaptation run, no source change)
- Dev only: ImageNet-C, stream Places365, 15 domains, seeds main / seed2 / seed3 (`E:/DOCO_SM/runs/<tag>/places365/{PO_LR,PO_LR_ALL}/<dom>/outputs.npz`).
- Labels used only for offline AUROC (known = label >= 0 = positive). SSB-Hard (also dev) reported descriptively, not used for the decision.
- No test stream (Textures, iNaturalist, SUN, NINCO) and no LAION-C is touched in this protocol.

## Scores (higher = known; orientation fixed a priori from the mechanism)
E_c = LSE(z_c), E_d = LSE(z_d), z = per-sample saved logits.
- Baseline B  : E_d (VRDD-2x detector, PO_LR_ALL energy).
- S1 (energy response) : E_d - E_c            (unknowns lose more energy under ALL compensation)
- S2 (logit response)  : -||z_c - z_d||_2
- S3 (combined)        : zs(E_d) + zs(E_d - E_c), zs = z-score over the domain's samples (unlabelled, offline/transductive; noted as limitation)
Also reported, not used for the decision: E_c, and (E_c+E_d)/2.

## Metric and decision rule
Per seed: AUROC per domain, mean over 15 domains. Variant V passes iff mean AUROC(V) >= mean AUROC(B) + 1.0 on
each of the 3 seeds. If >= 1 variant passes, the one with the highest 3-seed mean is frozen for a later held-out
protocol (IN-C test streams + LAION-C, separate freeze). If none passes: negative result recorded, contribution
stays as in AUDIT_BUKTI_VRDD_SEMPRO.md. Thresholds are not changed after seeing results.

## Known limitation (stated before results)
The two branches differ along the whole trajectory, not only by the per-sample compensation; saved logits are
pre-update for admitted and post-update for rejected samples in PO_LR. The score is a discrepancy between two
adapted models, interpreted as compensation response only if it passes.
