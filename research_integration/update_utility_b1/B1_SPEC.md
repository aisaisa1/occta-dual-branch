# Spec: B1 Shared-Bootstrap Continual Diagnostic

## Objective

Test the limited hypothesis that part of the prior U1 U2/U3 H(E) deficits may
come from arm-specific batch-0 bootstrap trajectories. For each of the two U1
Places365 streams, run native batch 0 exactly once, checkpoint the complete
post-bootstrap state, and start all matched arms from that checkpoint. Labels
may affect only adaptation admission from batch 1 onward.

This is an isolated diagnostic, not a proposed method. It covers only the two
U1 streams and stops before the 12-stream benchmark.

## Assumptions

1. `B2 recover-only` means the prior U2 mask: `native OR oracle-known`.
2. `B3 oracle-known` means the prior U3 mask: `oracle-known`.
3. `B0 native` uses the native update mask and native forward behavior.
4. "Pre-update known-class prediction correctness" means evaluation-only top-1
   correctness computed from routing-time, pre-adaptation predictions for known
   samples, stratified into native-accepted and recovered-known subsets. Native
   DOCO does not create or consume pseudo-label targets.
5. The limited pilot is all 15 ImageNet-C severity-5 domains and all 6 LAION-C
   severity-3 domains with Places365, not any other OOD stream.
6. Prior U1 results are immutable comparison inputs. No threshold or
   hyperparameter will be selected from test labels.

## Arms

| arm | batch 0 | update admission from batch 1 | routing/inference |
|---|---|---|---|
| B0 | shared native bootstrap | native | native |
| B2 | shared native bootstrap | native OR oracle-known | native |
| B3 | shared native bootstrap | oracle-known | native |

The native `_split_batch`, score, FIFO update, KMeans prediction, native
inference branch mask, output merge, loss definitions, optimizer type and
learning rate remain unchanged. Oracle labels index only adaptation inputs after
the checkpoint. Labels may be read after prediction for evaluation telemetry.

## Checkpoint Contract

Create one checkpoint per stream immediately after native batch 0. Each
checkpoint contains:

- wrapped model state and live prompt parameter;
- initial `model_state` and `optimizer_state` snapshots retained by DOCO;
- current optimizer state, even though native refinement rebuilds AdamW;
- `adapted_prompt_stats`, `train_info`, and FIFO score pool with order/maxlen;
- model train/eval flags and persistent scalar configuration;
- Python, NumPy, Torch CPU, and all CUDA RNG states;
- deterministic backend flags;
- exact first-domain sample/batch plan and continuation position;
- batch-0 paths, labels, logits, predictions, native mask, routing scores,
  losses, gradient diagnostics, and prompt telemetry.

Checkpoint serialization must be lossless. Restoration into a fresh native
model must recreate every listed tensor/array and RNG state exactly.

## Fixed Protocol

- Native config: `imagenet/cfgs/ood_doco.yaml`, seed 1, batch size 64,
  5000 ID + 5000 Places365 OOD.
- ImageNet-C severity 5, all 15 corruptions in native order.
- LAION-C severity 3, all 6 corruptions in native order.
- Exact S3/U1 sample identities and order, including `drop_last=True`.
- One fresh process/model restoration per arm and stream.
- Shared batch 0 is included once in every arm's first-domain metrics and trace;
  intervention begins at batch 1.
- State carries across domains within a stream and never across streams.
- No label-driven tuning, arm selection, threshold selection, or early stopping.

## Telemetry

Per batch:

- native and effective update counts;
- known/unknown counts and selected-known/selected-unknown composition;
- skipped-update flag and count ratio;
- raw/new/adaptation losses;
- final and mean gradient norm plus optimizer-step count;
- pre/post prompt vectors, update-vector norm, distance from shared checkpoint,
  and cosine direction diagnostics;
- pre-update known-class prediction counts and correctness, stratified into
  native-accepted known and recovered-known (`known AND NOT native`) subsets,
  all evaluation-only and never consumed by adaptation;
- paths/indices sufficient to prove matched order.

Prompt vectors are retained in compressed per-domain arrays so offline matched
analysis can compute B2/B3 versus B0 prompt-state distances and cosine
similarities between update directions without extra inference.

Per domain:

- known ACC, Energy AUROC, H(E), runtime, VRAM, sample and batch counts;
- paired B2/B3 deltas versus B0;
- paired change in deficit relative to prior U1 U2/U3 versus U0.

## Preflight

Preflight is CPU-only and must verify:

- frozen native/config hashes, unchanged from U1;
- corrected data roots for all 21 domains;
- native and isolated loader path/label order against immutable S3 caches;
- prior `results/u1_003` presence and integrity fingerprint;
- CUDA availability for later phases;
- output isolation under `research_integration/update_utility_b1/`.

## Exact-Parity Smoke

The small GPU smoke uses only the first two ImageNet-C gaussian-noise batches:

1. Run uninterrupted native batches 0 and 1 and capture outputs/state.
2. Save the post-batch-0 checkpoint.
3. Build a fresh model, restore the serialized checkpoint and RNG, and run the
   identical batch 1.
4. Require bitwise equality for paths, labels, routing scores, native mask,
   logits, losses, FIFO, prompt/model state, `adapted_prompt_stats`, and all
   persistent tensors after batch 1.
5. Require B0's isolated continuation wrapper to match uninterrupted native
   batch 1 exactly.
6. Confirm B2/B3 do not alter batch 0 and first apply their masks at batch 1.

No pilot may start unless every smoke check passes.

## Commands

```powershell
$env:PYTHONDONTWRITEBYTECODE='1'
$env:PYTHONUTF8='1'
$py='reproduction_setup\.runtime\mamba\envs\doco\python.exe'
& $py -B -m research_integration.update_utility_b1.run_b1 --phase preflight
& $py -B -m research_integration.update_utility_b1.run_b1 --phase smoke
& $py -B -m research_integration.update_utility_b1.run_b1 --phase pilot
& $py -B -m research_integration.update_utility_b1.analyze_b1
```

## Project Structure

```text
research_integration/update_utility_b1/
  B1_SPEC.md                 frozen protocol
  run_b1.py                  isolated preflight/checkpoint/smoke/pilot runner
  analyze_b1.py              offline paired analysis only
  tests/                     CPU unit tests for state and mask contracts
  results/b1_001/            new B1 artifacts only
  B1_REPORT.md               confirmed results and bounded interpretation
  commands.txt               exact executed commands
```

## Code Style

Use direct instance-local wrappers and explicit state dictionaries. Do not add
abstractions to native code.

```python
def effective_mask(arm, native_mask, labels):
    known = (labels >= 0) & (labels < 1000)
    if arm == "B0":
        return native_mask
    if arm == "B2":
        return native_mask | known
    if arm == "B3":
        return known
    raise ValueError(arm)
```

## Testing Strategy

- CPU unit tests: arm masks, state serialization round-trip on synthetic state,
  prompt distance/cosine calculations, fixed-order continuation, metric joins.
- Preflight: real paths, hashes, and complete 21-domain ordering against S3.
- GPU smoke: two-batch native/checkpoint/restoration bitwise parity.
- Pilot integrity: fresh process per arm/stream, completion markers bound to
  runner/config/checkpoint hashes, 156 batches and 9,984 samples per domain.
- Offline analysis: paired domain/order assertions and exact B0 comparison to
  prior U1/S3 where evidence exists.

## Boundaries

- Always: write only under `update_utility_b1`; preserve sample chronology;
  stop on any hash/order/parity/state mismatch; distinguish evaluation labels
  from model inputs; report confirmed observations separately from hypotheses.
- Ask first: changing arm definitions, stream scope, metrics, checkpoint
  boundary, or any tolerance from exact equality.
- Never: edit native DOCO, alter/download/move datasets, overwrite U1/S3/baseline
  artifacts, use labels for tuning, implement a deployable method, or launch the
  full 12-stream benchmark.

## Success Criteria

1. Preflight passes all native hash, data, ordering, and isolation checks.
2. One post-bootstrap checkpoint exists per stream with a complete manifest.
3. Fresh-model checkpoint restoration and B0 batch-1 continuation are bitwise
   equal to uninterrupted native execution.
4. B0/B2/B3 share identical batch-0 outputs and state; intervention starts only
   at batch 1 and affects only adaptation admission.
5. All three arms complete both continual streams with matched order and
   resume-safe per-arm outputs.
6. Required per-batch, prompt-vector, prediction-correctness, and per-domain
   artifacts are complete and internally consistent.
7. The report compares B1 deficits with prior U1 deficits, labels correlations
   as non-causal, and stops before any broader benchmark or proposed method.

## Stop Conditions

Stop before pilot on any native hash, data/order, checkpoint round-trip, RNG,
native B0 output/state, or intervention-isolation mismatch. During pilot, stop
the affected stream on any sample-order, state, telemetry, or completion
integrity mismatch; preserve failed attempts and do not publish partial arms.

## Open Questions

- Confirm the assumptions above, especially the B2/B3 mask definitions and
  interpretation of evaluation-only pseudo-label correctness.
