# PROTOCOL DB1-E3: fusion inside the adaptation — frozen-anchor co-adaptation for OCTTA (frozen 2026-11-21, before any E3 run)

## Hypothesis
Post-hoc fusion with a frozen foundation backbone is method-agnostic (DB1 Amendment D1: DOCO + DINOv2-L reaches almost the
same ACC as VRDD + DINOv2-L). A method contribution must use the frozen branch *during* adaptation. In OCTTA the adapting
branch drifts and its pseudo-labels are contaminated by unknowns; a frozen, corruption-robust second representation gives
(i) more accurate pseudo-labels (fused prediction) and (ii) a better known/unknown gate (fused detector). Using both inside
the update should raise the adapting branch itself, so that VRDD-E3 + frozen branch beats DOCO + frozen branch by a margin
that post-hoc fusion cannot give.

## Arm `PO_LR_XD` (harness copy of run_sm8 / run_sm10; classification path only)
- Everything as `PO_LR` (persistent AdamW, lr x6.5, native DOCO bootstrap on stream batch 0, native routing and
  L_stat + 0.5 L_reg on the native admitted set).
- Extra term per refine step: lambda · CE(student logits, y_hat_fused) on samples that are (a) admitted by the native mask
  and (b) known under the fused online detector (ZRUN score of VRDD-detection energy + candidate energy > 0, z-statistics
  from previous batches only, as in db1_e1_fusion.RunningZ). y_hat_fused = argmax of LOGP(student logits before the step,
  candidate logits), detached.
- Candidate logits: dinov2_l14_lc, read from the DB0 cache for the same sample in the same stream position (the candidate
  is frozen and deterministic, so cached logits equal online inference; the candidate's inference cost is still reported).
  The detection energy for ZRUN is taken from the PO_LR_ALL run of the same seed (detection path unchanged in E3).
- lambda in {0.5, 1.0}: two arms, selected on dev.
- Final prediction reported as LOGP(PO_LR_XD logits, candidate) and detection ZRUN (PO_LR_ALL, candidate), i.e. the D1
  configuration with the E3 student in place of PO_LR.

## Gates (dev: Places365 + SSB-Hard, seed 1, 5080)
- **Primary:** (VRDD-E3 + DINOv2-L, LOGP+ZRUN) − (DOCO + DINOv2-L, LOGP+ZRUN) >= +1.0 dev ACC **and** >= +1.0 dev H.
- **Secondary:** the E3 student alone beats PO_LR alone by >= +1.0 dev ACC (the frozen anchor improves the adapting branch).
- Safety: no domain with ACC collapse (> 5 pp below PO_LR on that domain).
- Attribution control if the primary gate passes: `DOCO_XD` (native DOCO with the same extra term and gate, fused detector
  built from DOCO energy) on dev, to show whether the gain needs VRDD's decoupled detection path.

## Decisions fixed at freeze (were open in the draft)
- The extra term is added to the same loss as L_stat + 0.5 L_reg and uses the same single backward / AdamW step
  (`run_xd.py: xd_forward_and_adapt`, a copy of the native `forward_and_adapt` plus the term).
- Fused-known gate: ZRUN score > 0 (z-scores of PO_LR_ALL energy and candidate energy, running statistics from earlier
  batches only, EMA 0.99, started at stream batch 0 and carried over domains, exactly `db1_e1_fusion.RunningZ`).
- The pseudo-label uses the student logits of the same forward pass (before the step), detached.
- Per refine step the harness logs admitted count, selected count, how often the fused label differs from the student's
  own argmax, and the extra loss (`xd_stats.csv`, `xd_summary` in run_state.json).
- Harness: `strong_method/run_xd.py` (copy of run_sm10.py + XD arms; run_sm10/run_sm8 unchanged), on the 5080 via
  `VRDD_HARNESS=run_xd`. Analysis: `dual_backbone/db1_e3_analyze.py`.
- Compute: candidate 309.5 M params, 60.9 s/domain inference (5080); its logits are read from the DB0 cache.

## Result note (2026-11-21, 5080 seed 1, dev; DB1_E3_REPORT.txt, commit c58bed1 on setup-5080)
Both arms FAIL the primary and the secondary gate; no collapse domain.
- PO_LR_XD05: student alone 67.04 vs PO_LR 66.23 (+0.80 < +1.0); fused ACC 70.90 / H 73.92 vs DOCO+cand 70.47 / 73.40
  (+0.43 / +0.52 < +1.0). Places +1.12 alone, SSB-Hard +0.49.
- PO_LR_XD10: +0.60 alone; +0.23 / +0.41 vs DOCO+cand.
- Smaller lambda is better (XD05 > XD10 on both streams). Of the +0.80 student gain only +0.27 survives fusion with the
  same candidate: what the student absorbs from DINOv2 is largely what LOGP fusion already provides.
DOCO_XD attribution control is not run (primary gate failed). Q3/Q4 of E3R_ANALYSIS_PLAN.md wait for audit R.
