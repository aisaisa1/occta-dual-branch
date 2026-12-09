# PROTOCOL SM14: DINOv2-anchored complementarity loss for the TRIADE detection branch (DACL)

Frozen 2026-12-09, committed before any number of this study was computed. Amendment ID on the 5080: A14.
5080 numbers only; no 3060 data. No threshold, lambda or rule below is moved after any number is seen.
Code: `sm14_dacl.py` (loss, K2 state, context), `make_run_sm14.py` -> `run_sm14.py` (8 asserted replacements of
run_sm12.py), `sm14_unit_test.py` (CPU, 16 tests, ALL PASS on the 3060 at freeze), `port_5080/run_sm_linux.py`
allowlist + `run_sm14`.

## Motivation (already-reported results)
- TRIADE+DINOv2+K2 = class from K2(PO_LR) fused with DINOv2; unknown score Z(lse K2(PO_LR_ALL)) + Z(lse DINOv2)
  (tables_part2.py:7-8, 105-117). Branch V = PO_LR, branch A = PO_LR_ALL.
- The two ViT energies are largely redundant: z-energy correlation V-A 0.855 (DET3, logs/pilot_det3_dev.md), V-D 0.638,
  A-D 0.681. A third score source alone gave +0.66 AUROC / +0.26 H (DET3, below its +0.30 rule).
- Score-selected subsets bias any statistic (CCMA stage 1, UDIR, CALPOP): the loss uses the whole batch, no selection.
- Post-hoc layers on fixed logits are saturated (seven NO-GO); this is an adaptation-time change of branch A only.

## Loss (refine steps of branch A; bootstrap of the stream unchanged)
  L_A = L_DOCO(A) + lambda * rho_B(r_A, r_V)^2
- L_DOCO(A): native layer-12 CLS moment loss + 0.5 L_reg, computed through the SM12 ML path with layer set {12}
  (SM12 gate T1: bitwise equal to PO_LR); persistent AdamW, lr x 6.5; every sample admitted (_ALL).
- e_A = lse(head(a * f_A + c)), f_A = prompted CLS feature (in graph); (a, c) = K2 affine of branch A's own K2 state
  BEFORE this batch (detached), state replayed on the branch's stored fp16 outputs, carried over the stream's domains,
  rule identical to final_tables_k2.K2 (EMA 0.9, 64-sample blocks).
- e_V = lse(K2_V(z_V)): constant, stored PO_LR logits of the same stream / seed / batch, K2 replayed from domain 0.
- e_D = lse(z_D): constant, DINOv2-L/14 lc cache of the same samples.
- r_X = (e_X - mean) - beta_X (e_D - mean), beta_X = cov(e_X, e_D) / var(e_D) on the batch (stop-gradient).
- rho_B = Pearson correlation of r_A and r_V over the 64 samples; skipped (term 0, logged) if a residual or e_D is
  constant or if no K2 state exists yet.
- Arms (only with the _ALL suffix): PO_LR_DACL0_ALL (lambda 0: rho logged, never added; gate arm),
  PO_LR_DACL1_ALL (lambda 1), PO_LR_DACL10_ALL (lambda 10). Two non-zero values because rho^2 <= 1 while the native
  loss is O(10-60) (SM12 log); fixed now, never tuned.

## Gates on the 5080 (any failure -> BLOCKED, no verdict read)
- T0: `sm14_unit_test` ALL PASS on the 5080; `make_run_sm14` output == run_sm14.py.
- T1: SM14_K2_SRC = the source-moment file used by tables_part2 for the K2 rows on the 5080 (sha256 recorded);
  SM14_DROOT = the 5080 DINOv2-L/14 lc cache used by tables_part2 (labels gated per domain in Ctx).
- G0 (lambda-0 parity): PO_LR_DACL0_ALL, places365, seed 1, domain 0, 20 batches, own tag `sm14gate`,
  SM14_V_TAG=main: logits and used mask bitwise equal to the stored `main` PO_LR_ALL domain 0 batches 0-19;
  dacl_ok True and rho finite on every refine batch.
- E0: T recomputed by the analysis == tables_part2 stream/seed row 'TRIADE+DINOv2+K2' for places365 seed 1
  (|d| <= 1e-9 per domain).

## Screen: Places365 (dev), seed 1, IN-C sev 5, 15 domains, r 0.50, tag main
- Runs: PO_LR_DACL1_ALL and PO_LR_DACL10_ALL, domains 0-14 (about 2 GPU hours).
- System T-D(lambda) = T with PO_LR_ALL replaced by the arm; everything else, including the class branch, unchanged
  (ACC identical to T by construction; only AUROC and H move).
- Selection: the lambda with the higher mean H over the 15 domains (dev selection, stated now).
- GO iff the selected arm has (a) mean dH >= +0.30 vs T, (b) dH > 0 in >= 10/15 domains, (c) no domain dH < -1.00.
  For scale: with ACC fixed near 70.8, +0.30 H needs about +0.75 AUROC.
- Reported regardless: per domain dAUROC / dH for both lambdas; mean logged rho_B per domain for DACL0 / 1 / 10 (did the
  loss decorrelate?); Pearson r of z-energies V-A per domain vs T; branch-A own ACC; prompt norm; runtime / VRAM.
- Risk stated now: no oracle ceiling exists for this loss; decorrelation may also remove detection signal.

## After the screen
- NO-GO: recorded; DACL closed for this backbone.
- GO: confirmation with the same arm, no retuning, as SM13 stage 2 (IN-C 5 confirmatory streams x seeds 1-3, Places365
  seeds 2-3, LAION-C 6 streams x seeds 1-3; CONFIRMED-IN-C: mean dH > 0, CI95 lower > 0 by cluster bootstrap over the
  15 stream-seed clusters, B 10000, seed 0, >= 45/75 wins; LAION-C NO-HARM: mean dH >= -0.10, no stream < -0.50).
  Stage 2 GPU only with explicit researcher authorisation. A combination with SM13 (MLL2 class branch) is a separate
  amendment.
- Order: GPU only after SM13 stage 2 has finished; one GPU job at a time.

## Outputs
PACE_FINAL/17_triade_dacl/: GATES.md, gates.json, SCREEN.md, screen_per_domain.csv, verdict.json.

## Amendment SM14-A1 (2026-12-09, researcher decision, before any SM14 number)
Confirmation is pre-authorised: if the screen is GO, start the confirmation runs immediately with the selected lambda
(same arm, no retuning, rules of "After the screen" unchanged). NO-GO or any BLOCKED gate: stop. Order unchanged
(after SM13 stage 2; one GPU job at a time).
