# DOCO-USAC V1 Smoke Test Report

## Phase A: CPU/unit tests

Command:

```text
python -m unittest -v test_usac_core.py
```

Result: **PASS, 6/6 tests**.

Covered: nested masks with duplicate scores, degenerate KMeans separation,
exact fresh AdamW first step, agreement-without-transfer rejection,
strict fallback decision, and trust-region clipping.

## Phase B: GPU smoke

Protocol: Gaussian noise severity 5, seed 1, batch size 64, three batches,
RTX 3060 12 GB environment. Runs:

- `FORCED_NATIVE_smoke`: 3 batches, original/native behavior through the
  isolated runner's forced-native path.
- `USAC_smoke`: 3 batches, frozen USAC controller.

### USAC checks

- Samples: 192; score pool length: 192.
- Membership sizes on refine batches: strict/native/expanded = `18/34/41`
  and `20/32/41`; `S ⊆ N ⊆ E` passed.
- Controller actions: `NATIVE_STEP=0`, `STRICT_STEP=0`, `ABSTAIN=2`.
- Reasons: both refine batches `transfer_gate_failed`; no threshold changes.
- Alignment: 6 ID/OOD checks, all argmax-equal; maximum absolute logit
  differences: `1.91e-5` (below the `1e-4` contract threshold).
- Target-label use by controller: false.
- `train_info` SHA256: `54d566bbe7f56461f79874b95cf416f74a0cdf9b7a42b16eeab14154c7881506`.
- Original source SHA256 verification: all frozen files matched.

**Phase B result: PASS.** The run is intentionally stopped here. No full cell,
six-arm evaluation, or ablation was launched.

## Coverage limitation

The smoke did not accept an update on a distinct candidate set. This is not a
smoke failure: the frozen transfer gate correctly abstained. It is an explicit
accepted-branch coverage gap to resolve only with an approved follow-up test;
the controller was not weakened or forced for this report.
