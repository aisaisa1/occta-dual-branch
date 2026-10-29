# Next Experiment Contract — minimum causal test of adaptation-state effects (NOT EXECUTED)

Purpose: isolate the causal effect of DOCO's **update-set composition** (which samples produce the
prompt update) from **branch reassignment** (which inference branch/prompt-timing each sample's
logits come from). The oracle A1 run (`oracle_diagnostic/`) changed both at once, so its
NO-GO on H (ΔH +0.44 pp) does not answer the adaptation-state question. This contract specifies
the minimum test that does. It is written for approval; nothing here has been run.

## Motivation from this gate

The estimator gate (`estimator_gate_report.md`) measured a **real but marginal** selection bias in
the native update set (median ≈ 12–16% of σ_A, 0.6–0.8× natural drift, reliably above sampling nulls)
and **negligible** contamination bias. Combined with the oracle's +2.65 pp energy-AUROC signal and
−1.12 pp ACC under the conflated intervention, the remaining open causal channel is whether
update-set composition alone changes the adaptation state enough to move metrics. This is the
minimum measurement that answers it; expected effect size is small, and a null result closes the line.

## Arms (seed 1, gaussian_noise sev5 only — the cell with the larger selection bias)

| Arm | Update set (gradients, `L_stat`/`L_reg` input) | Inference branch assignment & merge | Runs |
|---|---|---|---|
| **U-oracle** | true shifted-known (label 0–999) every batch | **native mask, untouched** (`_predict_id_mask` output; ID pre-step / OOD post-step timing unchanged) | 1 new |
| **Control** | native admitted set | native mask | reuse gateD for merged readout; 1 authorized native replay **only** for the probe readout |

Patch point (only place labels enter): inside `DOCO.forward` (`doco.py:236-281`), the tensors
passed to `_bootstrap_new_prompt` / `_refine_existing_prompt` / `_compute_raw_id_alignment_loss`
(`x_id`, `raw_cls_features_id`, and the corresponding `raw_sim_matrix`) are built from the
true-known subset instead of `x[id_mask]`. Everything else — `_split_batch` routing, KMeans pool
updates, `id_mask` used for `x_id/x_ood` branch selection in inference and for `_merge_outputs`,
all hyperparameters, RNG, loader — runs identically to native. No other code touched.

## Readouts (pre-registered)

- **R1 — native merged metrics** (acc / AUROC{-entropy, energy} / H, definitions frozen at
  `octta_metrics.py:134-228`): U-oracle vs existing gateD. Branch assignment is identical by
  construction (assert native-mask agreement ≥ 99.9% and exact path/label sequence), so any
  metric difference is attributable to the prompt trajectory = **adaptation state**.
- **R2 — fixed-probe readout** (same protocol as `oracle_diagnostic`: 625 samples
  index % 16 == 0, positions after batches [0, 38, 77, 116, 155], `PromptViT.forward` under
  no_grad with the arm's saved prompt, live-prompt non-mutation asserted): U-oracle vs the
  authorized control replay (equivalence assertions vs gateD as in
  `oracle_diagnostic/protocol_freeze.json`: paths/labels exact, mask/pred agreement ≥ 99%,
  metric Δ ≤ 0.5 pp, final prompt l2 rel Δ ≤ 0.001; failure → R2 INCONCLUSIVE, R1 retained).

## Decision gates (frozen before any run)

Noise band 0.5 pp. State effect declared if **either** R1 shows ΔH ≥ +1.0 pp **or** ΔAUROC-energy
≥ +1.0 pp (direction either way is informative; a negative Δ is reported as state harm from
excluding unknowns / admitting hard shifted-knowns). Otherwise: adaptation-state effect NOT
DETECTED at this sensitivity → close the routing/selection line permanently. Budget: ≤ 2 GPU runs
(~6 min each), one cell, one seed; no sweeps, no brightness arm, no threshold or hyperparameter
changes; stop after the two readouts are computed.

## Explicit non-claims (carry forward)

- Even a positive result is a total-state effect of earlier update-set decisions; it does not
  isolate individual-sample effects or remove historical closed-loop feedback.
- It does not rescue the mask-selection repair as a direction by itself (oracle NO-GO on H stands);
  it only closes the adaptation-state channel.
- Labels are used only to construct the oracle update set (diagnostic upper bound, not deployable).

## Status

SPECIFIED ONLY. No code written under `oracle_diagnostic/` for this test, no runs, no approval sought.
Execution requires explicit sign-off against this contract as written.
