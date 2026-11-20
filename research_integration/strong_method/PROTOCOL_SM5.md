# SM-5 protocol: review-driven controls and cheap variance reduction (frozen 2026-11-17, before any SM-5 outcome)

## Audit of the external review (accepted = theoretically sound and consistent with our evidence)
| Suggestion | Decision | Reason |
|---|---|---|
| Report everything vs the same baseline (mean of DOCO seeds) with std | ACCEPT | done in diag/d12 (baseline 3 seeds) |
| Compute-matched control: DOCO K-seed ensemble without modification | ACCEPT | VRDD prediction already is a plain DOCO seed ensemble; add the 4-seed ensemble (same 4 trajectories as VRDD) as the matched control once seed 4 exists |
| Ablation A0 + A0_ALL only | ACCEPT, done | K=1 decoupling: H +1.61 (mean over 3 seeds), ACC 0, AUROC +4.12 |
| Direct test of variance reduction | ACCEPT, done | all ACC gain on the 26% knowns with member disagreement; Brier ambiguity decomposition exact |
| Mechanism of the detection path | ACCEPT, done | diag/d13: unknown feature norm shrinks 11% vs known 2%; energy d' 1.26 -> 1.49 |
| Single-trajectory averaging instead of K runs | ACCEPT as A0X | Polyak/EMA iterate averaging is the textbook variance reducer for noisy (sign) SGD; costs inference only |
| lr sweep with persistent AdamW | PARTLY: one step-matched control PO_LR | a sweep tuned on the evaluated stream is not admissible; one control separates SNR weighting from step shrinkage |
| Treat SS as data-access change, keep source budget equal | ACCEPT | VRDD uses DOCO's own 300-image statistics; SS is reported only as a separate, flagged variant |
| H metric is non-standard | REJECT as stated | H = 2 ACC AUROC/(ACC+AUROC) is DOCO's Table-1 H-score (the protocol we must match). Add OSTTA-style H (known acc vs unknown rejection) as a secondary metric in the final report |
| ML per-layer weighting | REJECT | ML failed on ACC by -3.2; reweighting is tuning on the test stream with no mechanism-level reason |
| Structural-term (beta) ablation | REJECT for now | DOCO component, not ours; prior beta screening exists (beta_optimization/) |
| Routing sensitivity (FIFO, k) | DEFER | reporting item, not a lever (selection capped ~ +1 pp) |

## Arms (run_sm5.py, Places, seed 1)
- **A0X**: native trajectory (bitwise A0 parity every batch). Extra outputs per batch:
  logits under EMA of saved prompts, p_bar_t = d p_bar_{t-1} + (1-d) p_t, d in {0.5, 0.9, 0.97} (carried across domains),
  and logits of hflip(x) under the post-update prompt.
- **PO_LR**: persistent AdamW, lr x 6.5 (native step size).

## Predictions (frozen)
- If iterate averaging reduces trajectory variance: some d gives ACC >= A0 + 0.5 with a single trajectory.
  All three decays are reported; none is selected for the headline unless it also holds on held-out streams.
- Flip TTA: mean prob of (DOCO output, flip) raises ACC mainly on low-confidence knowns.
- PO_LR >= A0 on H would mean PO failed because of step shrinkage, not because of SNR weighting.
