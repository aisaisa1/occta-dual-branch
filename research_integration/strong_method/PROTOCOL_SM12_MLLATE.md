# PROTOCOL SM12 (FROZEN 2026-12-05, before any SM12 run): late-layer moment alignment on PO_LR (ML-late)

Status: spec only. Harness (run_sm12.py) not written yet; no GPU run is authorised by this file. The 5080 screen starts
only after the current 5080 GPU work (PART 10) has finished and the user has authorised it (GPU concurrency rule).

## Prior evidence (stated before any SM12 number)
- ML (SM-1, 2026-11-17): moment alignment averaged over all 12 per-layer CLS vectors (FOA convention), NATIVE optimizer
  (fresh AdamW each batch): ACC 62.78 (-3.17 vs A0), AUROC +0.60, H -1.87, 3/15 domains; blur domains about -6 ACC.
  PO_ML (persistent AdamW, unscaled lr) stopped at 5/15 for futility (ACC -5.02).
- SE heads on source features: early layers carry almost no class information under severity-5 corruption (internal
  heads L1-L5 0.1-0.5% top-1), consistent with "early-layer alignment distorts features the head relies on".
- Target accuracy is not the mechanism (SS10 dose-response FAILED); final-layer moments are already aligned (D2 +0.10 ACC).
- Never tested: alignment restricted to the LATE layers, and any multi-layer alignment on top of PO_LR (the current F).

## Question
Does adding the CLS moment terms of the last blocks (10-11) to the native layer-12 term raise the ACC of the
classification path F = PO_LR, without lowering the PACE H (F + K2 + DINOv2)?

## Arms (classification path; harness run_sm12.py = copy of run_sm11.py with asserted edits; run_sm11 untouched)
| Arm | layers in L_stat (CLS vectors) | optimizer |
|---|---|---|
| PO_LR (reference, existing 5080 seed-1 run) | 12 (native) | persistent AdamW, lr 0.1 x 6.5 |
| PO_LR_MLL3 | 10, 11, 12 | as PO_LR |
| PO_LR_MLL2 | 11, 12 (second preregistered point) | as PO_LR |
- Layer l < 12 = CLS output of block l passed through block (l+1).norm1 (exactly the ML code path of run_sm11.py);
  layer 12 = final norm CLS with DOCO's own train_info (native target). Layers 10-11 targets from src_stats_ml.pt
  (1,865 images; 5080 copy at WORK/DOCO_SM/src_stats_ml.pt, sha256 must equal the 3060 file).
- L_stat = mean over the included layers of (||sd_l - sd_s,l|| + ||mu_l - mu_s,l||) (same averaging as ML, so the only
  differences to ML are the layer set and the optimizer); L_reg (beta 0.5, raw anchor, final layer) unchanged.
- Refine steps only; stream bootstrap (batch 0, 50 steps) native (bitwise batch-0 parity gate unchanged). Native routing,
  prompts only, no LN.

## Harness gates (CPU / smoke, before the screen)
- T1: with layer set {12} the ML-late loss path equals PO_LR bitwise (loss, gradient, 3-step trajectory) on a pinned batch.
- T2: forward of the multi-layer path equals native forward_features bitwise (as test_ml_equiv.py).
- T3: src_stats_ml.pt hash equal on 3060 and 5080.
Any gate failure -> BLOCKED, nothing run.

## Screen (5080, Places365 dev, seed 1, 15 domains)
- Selection: the arm with the higher mean ACC (dev selection, stated now).
- PASS iff the selected arm:
  (a) dACC >= +0.50 vs PO_LR (5080, seed 1, 66.09), ACC higher in >= 9/15 domains;
  (b) no domain collapse (domain ACC < PO_LR - 5 pp);
  (c) PACE H (F + K2 + DINOv2, PACE_FINAL code, F replaced by the arm) >= PACE H with PO_LR - 0.10.
- Reported regardless: per-domain ACC / AUROC / H for F, F+K2 and PACE; per-layer loss terms; prompt norm; runtime/VRAM.
- If PASS: separate amendment before seeds 2-3, the other streams and LAION-C (same arm, no retuning). If FAIL: recorded,
  multi-layer alignment closed for this backbone.
- Ceiling context (stated now): SM11 (+LN capacity) +0.36 ACC, SM10 (admission) +0.12, U1 oracle admission <= +0.63.
  A pass of (a) would be the largest single classification-path gain since PO_LR (+1.22).
