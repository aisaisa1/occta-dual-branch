# Contract flaw report — matched causal prompt-update diagnostic (STOPPED BEFORE EXECUTION)

Status: **STOPPED per task instruction** ("If there is a flaw, STOP and report the minimum
necessary correction"). No counterfactual run, no control replay, no GPU work performed.
No files outside this subdirectory were modified; all `imagenet/` hashes untouched (verified
post-hoc below).

## Flaw found (integrity of the pre-registered R1 validity check — not causal identification)

`next_experiment_contract.md` (lines 37-38) pre-registers, for readout R1 (U-oracle vs existing
gateD, native merged metrics):

> "Branch assignment is identical by construction (assert native-mask agreement ≥ 99.9% and
> exact path/label sequence), so any metric difference is attributable to the prompt
> trajectory = adaptation state."

This assertion is **unsatisfiable by design**:

- The U-oracle arm's only intervention is update-set composition (true-known instead of
  native-admitted). That changes the prompt after batch 0.
- Routing features are the *prompted* CLS under the saved adapted prompt (`vpt.py` via
  `doco.py:79-84`), feeding scores → OOD pool → KMeans → `_predict_id_mask`. From batch 1 on,
  a different prompt produces different routing scores and therefore a different native mask —
  computed by the *unmodified* native code, as the contract requires.
- Empirically confirmed from existing artifacts (read-only): under the A1 trajectory, the
  in-run **native** mask (no override; `mask_trace.npz['native']`) agrees with the gateD mask on
  only **88.63%** of the 9984 samples (batch 0 = 100.00%, batch 1 = 92.19%, median batch 89.1%,
  **155/156 batches below 99.9%**, 1135 samples flipped). U-oracle's divergence will be smaller
  (A1 additionally forced the inference mask — 67.47% forced-vs-gateD agreement), but any
  nonzero prompt divergence makes ≥99.9% aggregate agreement impossible: even ~90 flipped
  samples (~0.9%) would fail the gate.

Consequence under a strict reading: R1's validity gate fails regardless of the actual metric
values → the experiment is forced to INCONCLUSIVE by a mis-specified check, wasting the two
authorized GPU runs and producing no verdict. That is an **integrity flaw in the decision rule**.

What is **not** broken: the causal identification. In both arms the mask is computed by native
`_predict_id_mask` from each arm's own state; there is no direct branch override and no label
injection into routing. Mask divergence is a *descendant* of the intervention (update set →
prompt → routing → mask), i.e. a mediated effect of adaptation state, not a co-intervention.
R1 therefore still identifies the total effect of update-set composition — including
state-induced routing changes — exactly the channel this diagnostic exists to measure
(distinct from A1, where labels directly overrode the inference mask).

## Minimum necessary correction (two clauses; no redesign, no expansion)

1. **Replace the equivalence gate.** The ≥99.9% mask-agreement assertion becomes:
   (a) batch-0 bitwise identity of native routing scores and mask vs gateD (anchors identical
   initial prompt/model/RNG and identical native routing code — same check that passed for the
   A1 smoke);
   (b) exact full-stream match of sample paths, labels, batch order, and corruption
   (9984/9984, same as A1 verified);
   (c) equality of the source-statistics fingerprint (`train_info` hash) across arms;
   (d) per-batch native-mask agreement vs gateD reported **descriptively** as a state-mediated
   divergence statistic (expected to drop below 100% after batch 0; NOT an equivalence gate,
   NOT grounds for INCONCLUSIVE).
2. **Restate the R1 claim.** Metric deltas vs gateD are the total effect of update-set
   composition mediated through the adaptation state — state-induced routing/branch changes
   included; no direct inference-branch reassignment occurs in either arm. (R2 fixed-probe
   readout, the control-replay equivalence thresholds, decision gates, and all non-claims are
   unchanged.)

Everything else in the contract — arms, patch boundary, budgets (≤2 runs), readouts, decision
gates (ΔH ≥ +1.0 pp or ΔAUROC-energy ≥ +1.0 pp, 0.5 pp noise band), non-claims — was reviewed
and found consistent with the validity requirements; no other integrity or identification flaw
found.

## Status

Awaiting sign-off on the corrected contract clauses above. No runs executed (0/2 budget used).
