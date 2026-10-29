# U1 Native Continual Oracle Update-Only Diagnostic

## Verdict: COMPLETED

The corrected preflight, exact-parity GPU smoke, and matched U0-U3 two-stream
continual pilot all passed. Final artifacts are under `results/u1_003/`.
The prior `u1_001` stop and the preserved `u1_002` hash-check attempt were not
overwritten. No native source, dataset, S3 cache, or baseline artifact changed.

## Gates

### Preflight: PASS

- Corrected ImageNet-C OOD layout:
  `PLACES365-C/<corruption>/5/val_256`.
- All 15 ImageNet-C and 6 LAION-C ID/OOD roots exist.
- All seven frozen native/config SHA-256 values match, including
  `octta_data.py` (`596c0753...`) and `octta_main.py` (`97c659b6...`). The old
  prose report omitted the `b` in the latter; `u1_001/preflight.json` retained
  the correct machine-recorded hash.
- Native `load_eval_with_ood` and the isolated U1 pilot loader each match the S3
  cache path and label order exactly for every domain: 21/21 domains and
  209,664/209,664 samples.

### Exact-parity smoke: PASS

For ImageNet-C gaussian-noise batch 0 (64 samples), native paths, labels,
routing scores, KMeans mask, logits, and all three losses are bitwise equal to
the immutable S3 cache. The isolated patched-U0 control is bitwise equal to a
fresh native run for all outputs and persistent prompt/FIFO state. The gradient
trace captured all 50 bootstrap optimizer steps; final gradient norm was
`0.1962314`.

## Intervention audit

- Native `_split_batch` remains the only routing/KMeans operation.
- Routing-time raw features are captured passively and reused; there is no extra
  raw routing forward.
- Oracle labels enter model behavior only through the update admission mask.
- Update masks index adaptation images and raw alignment/regularizer features.
- Native `id_mask` remains the inference branch and output merge mask.
- Native pre-update prompt timing is retained for ID logits; OOD inference keeps
  native post-update timing.
- U0 calls native forward unchanged in the pilot. The patched-U0 smoke control
  certifies the isolated implementation when `update_mask == native_mask`.
- Every non-skipped adaptive batch records gradient norm, mean gradient norm,
  optimizer-step count, and prompt change.

Across 13,104 batches, all registered mask identities passed with zero
mismatches:

| arm | checked identity |
|---|---|
| U0 | `update == native` |
| U1 | `update == native AND known` |
| U2 | `update == native OR known` |
| U3 | `update == known` |

There were zero non-skipped batches with a missing/non-positive gradient trace
and zero unexpected optimizer-step counts. U0 metrics for all 21 domains exactly
recompute from S3 logits.

## Pilot results

Each arm/stream ran in a fresh process and model lifecycle. State carried across
domains only within its stream. The pilot contains 84 domains, 838,656 evaluated
samples, 84 per-domain traces, and eight validated completion markers.

Mean domain metrics and deltas versus U0 (deltas in percentage points):

| stream | arm | ACC | AUROC-E | H(E) | dACC | dAUROC-E | dH(E) |
|---|---:|---:|---:|---:|---:|---:|---:|
| ImageNet-C | U0 | 64.424 | 80.053 | 71.249 | - | - | - |
| ImageNet-C | U1 | 65.051 | 78.038 | 70.839 | +0.626 | -2.015 | -0.410 |
| ImageNet-C | U2 | 63.786 | 80.401 | 70.956 | -0.638 | +0.348 | -0.293 |
| ImageNet-C | U3 | 63.969 | 79.951 | 70.907 | -0.455 | -0.103 | -0.342 |
| LAION-C | U0 | 23.461 | 60.739 | 32.192 | - | - | - |
| LAION-C | U1 | 21.955 | 62.679 | 30.790 | -1.506 | +1.940 | -1.403 |
| LAION-C | U2 | 21.110 | 60.241 | 29.601 | -2.350 | -0.498 | -2.592 |
| LAION-C | U3 | 22.857 | 60.170 | 31.588 | -0.604 | -0.569 | -0.604 |

No oracle update-admission arm improves mean H(E) over native U0 on either
stream. U1 removes native false admissions but also retains native false
rejections: on ImageNet-C it raises ACC while reducing AUROC; on LAION-C it
raises AUROC while reducing ACC. U2 and U3 also fail to improve H(E). These are
two-stream, one-seed diagnostic results, not a deployable method or a
significance claim.

## Artifacts

- `results/u1_003/preflight.json`
- `results/u1_003/smoke.json` and `smoke/U0/gaussian_noise/parity.json`
- `results/u1_003/pilot/<stream>/<arm>/complete.json`
- `results/u1_003/pilot/<stream>/<arm>/attempts/a1/<domain>/batch_trace.csv`
- `results/u1_003/pilot/<stream>/<arm>/attempts/a1/<domain>/metrics.json`
- `results/u1_003/domain_metrics.csv`
- `results/u1_003/arm_deltas.csv`
- `results/u1_003/stream_summary.json`

The failed `u1_002/preflight.json` is retained as evidence of the corrected
expected-hash transcription; no GPU work was launched from that failed gate.
