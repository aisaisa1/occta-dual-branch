# U1 Native Continual Oracle Update-Only Diagnostic

## Objective

Measure the causal effect of continual adaptation sample admission while leaving
native routing, scores, KMeans, FIFO chronology, prompt optimizer, losses, and
native inference branch assignment unchanged.

## Arms

| arm | update admission mask |
|---|---|
| U0 | native mask |
| U1 | native mask AND oracle-known |
| U2 | native mask OR oracle-known |
| U3 | oracle-known only |

Oracle labels may affect only the update admission mask. They must not affect
predictions, scores, KMeans state, prompt targets, thresholds, or arm selection.

## Fixed protocol

- Native config: `imagenet/cfgs/ood_doco.yaml`, seed 1, batch size 64,
  5000 ID + 5000 Places365 OOD, ImageNet-C severity 5, LAION-C severity 3.
- ImageNet-C stream: all 15 corruptions in native order.
- LAION-C stream: all 6 corruptions in native order.
- One fresh process/model per arm and stream; reset only at stream start.
- No full 12-stream benchmark and no proposed-method implementation.

## Required artifacts

`preflight.json`, `smoke/`, `pilot/<stream>/<arm>/`, per-batch CSV traces,
per-domain CSV metrics, arm deltas, `U1_REPORT.md`, and `commands.txt`.

## Stop conditions

Stop before pilots if native source hashes, data layouts, loader ordering,
first-batch native mask/score parity, or smoke state isolation fails.
