# Contract patch — matched causal prompt-update diagnostic (v2, FROZEN BEFORE ANY RUN)

Applies to: `estimator_gate/next_experiment_contract.md` (v1). V1 was correctly STOPPED
before execution (`contract_flaw_report.md`): its R1 equivalence gate (native-mask agreement
≥ 99.9% vs gateD) is unsatisfiable under closed-loop adaptation (verified: A1-trajectory
native masks agree with gateD on only 88.63%; 155/156 batches < 99.9%). This v2 patch is
approved in principle; an additional implementation hazard (logit-to-sample misalignment)
required the separated-mask implementation contract below. Nothing has been executed yet.

## Approved corrections (from v1)

1. **Cross-arm native-mask equivalence removed.** Control validity now uses: batch-0 native
   score/mask bitwise equivalence vs gateD; exact full-stream path/label/order/corruption
   match; source-statistics (`train_info`) equivalence (established via the authorized control
   replay; gateD did not persist `train_info` — limitation reported). Later native-mask
   divergence between UORACLE and gateD is reported **descriptively** as a state-mediated
   observation, never as an equivalence gate.
2. **R1 interpretation.** Metric deltas = total effect of oracle update-set composition
   mediated through the adaptation state (state-induced routing changes included). No direct
   inference-branch override exists in either arm.

## Implementation contract (separated masks — resolves the logit-alignment hazard)

Original `DOCO.forward` (`doco.py:236-281`) passes `x_id = x[id_mask]` to both the gradient
step AND the inference merge, so `outputs_id` membership/order must equal `id_mask`. Substituting
an oracle update set into that single mask would corrupt output dimensions/alignment. Required
wiring (implemented as an instance-level monkey-patch of `DOCO.forward` in experiment-owned
runner code; original files untouched):

- `native_mask` — always computed by original `_predict_id_mask` (score-pool + KMeans,
  `doco.py:94-106`), executed unchanged. Used for: inference-branch membership
  (`x[native_mask]` ID branch, `x[~native_mask]` OOD branch) and `_merge_outputs`.
- `update_mask` — true shifted-known (`label 0..999`) in UORACLE; `:= native_mask` in CONTROL.
  Controls: samples passed to `_bootstrap_new_prompt` / `_refine_existing_prompt` gradient
  steps, `_compute_raw_id_alignment_loss` (raw statistics), and the structural regularizer
  (`raw_sim_matrix` and prompted sim built from the update set).
- **Native-ID logits**: evaluated on `x[native_mask]` under the **pre-update** prompt
  (saved prompt at batch start / prompt before the final warmup step at bootstrap), matching
  original timing (original `outputs_id` are pre-step logits, `forward_and_adapt`
  `doco.py:380-404`). Deterministic (timm `vit_base_patch16_224`, drop_rate=0), so a no_grad
  eval forward with the same prompt/weights equals the original in-step forward.
- **Native-OOD logits**: `_infer_ood(x[~native_mask])` under the post-update prompt — original
  behavior (`doco.py:264`).
- **Bootstrap (batch 0)**: 50 warmup steps run on the update set; ID inference uses the
  pre-final-step (49-step) prompt on `x[native_mask]` — original timing
  (`outputs_id` = last warmup forward, `doco.py:187-203`).
- `outputs_id`/`outputs_ood` row counts and sample identities exactly match their branch
  masks; assertion in-run + independent smoke recomputation.
- Oracle labels enter ONLY `update_mask`. Never in routing scores, KMeans, native mask,
  inference branch assignment, prediction scores, or evaluation features.
- Optimizer reset/rebuild, EMA prompt-stats updates, `loss_raw`, `reg_beta`, warmup/refine
  steps, LR, loader, RNG semantics preserved (all via original methods; only wiring changed).

## Readouts (unchanged from v1, clarified)

- **R1** native merged metrics (acc / AUROC{-entropy, energy} / H; `octta_metrics.py:134-228`):
  UORACLE vs existing gateD. Batch-0 scores/mask bitwise-equal asserted; stream alignment
  exact; mask divergence reported descriptively.
- **R2** fixed probe (625 samples index%16==0, positions after batches [0,38,77,116,155],
  `PromptViT.forward` no_grad, arm's saved prompt, live-prompt non-mutation asserted):
  UORACLE vs the **authorized control replay** (1 run). Control-replay equivalence vs gateD:
  paths/labels exact, pred agreement ≥ 99%, metric Δ ≤ 0.5 pt, final prompt l2 rel Δ ≤ 0.001;
  mask agreement reported descriptively only. Failure → R2 INCONCLUSIVE, R1 retained.
- **R2 pre/post margins** (additive, same runs): at each probe position, an additional
  pre-update probe with the prompt state at the start of that batch (batch 0: initial prompt).
  Paired mean true-class margins (logit[y] − max_{j≠y}) on held-out known probe samples,
  pre vs post, separate immediate-update from accumulated-state effects.

## Decision gates (frozen; signed vs absolute made explicit)

Noise band 0.5 pt. Deltas are UORACLE − control (R1: vs gateD; R2: vs control replay,
final position 155 unless stated).

- `cross_R1` := (ΔH_energy ≥ **+1.0**) OR (ΔAUROC-energy ≥ **+1.0**)  → improvement, favors counterfactual.
- `neg_R1`   := (ΔH_energy ≤ **−1.0**) OR (ΔAUROC-energy ≤ **−1.0**)  → oracle update set hurts.
- `cross_R2` / `neg_R2`: same signed thresholds on R2, only if R2 valid.
- **SUPPORTS ADAPTATION HARM**: `cross_R1` AND ( `cross_R2` OR (R2 valid AND NOT `neg_R2`) ).
- **DOES NOT SUPPORT HARM**: NOT `cross_R1` (regardless of `neg_R1`; a negative Δ is reported
  as state harm from the oracle update set, i.e. native selection-conditioned updates are not
  the inferior ones).
- **INCONCLUSIVE**: (`cross_R1` AND R2 invalid) OR (`cross_R1` AND `neg_R2`) OR (`neg_R1` AND `cross_R2`).
- Thresholds fixed before results; single stream/seed — practical decision criteria, not
  significance tests.

## Budget and stopping

Smoke (3 batches × {NATIVE, CONTROL, UORACLE}) must PASS before any full run. Then at most
**one** UORACLE full run (156 batches, gaussian_noise sev5, seed 1) + **one** authorized
CONTROL replay (same cell, with probe). No sweeps, no new seeds/cells/datasets/losses, no
SSRA/SCDC, no method implementation. Stop after analysis + reports.

## Non-claims (carry forward from v1 + oracle)

Even a positive result is a total-state effect of update-set composition; no individual-sample
attribution; no closed-loop feedback removal; oracle labels not deployable; does not rescue
mask-selection repair (oracle-routing NO-GO on H stands).
