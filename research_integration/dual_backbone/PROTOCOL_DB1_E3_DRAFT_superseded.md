# PROTOCOL DB1-E3 (DRAFT, not frozen): fusion inside the adaptation — frozen-anchor co-adaptation for OCTTA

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

## Not yet decided (to fix before freezing)
- Exact insertion point of the extra loss in the harness (same backward as L_stat/L_reg vs separate step).
- Whether the fused-known gate uses threshold 0 or the native admission count per batch (as SM10).
- Compute report: candidate params 309.5 M, 60.9 s/domain inference on the 5080.
