# DOCO-USAC V1 VRAM and Latency Report

Hardware/runtime: RTX 3060 12 GB, torch 2.0.1+cu117, certified DOCO Python
environment. Measurements include the three-batch smoke stream after model
construction; `build_s` is reported separately.

| Run | Build seconds | Stream seconds | Peak allocated MiB | Batches |
|---|---:|---:|---:|---:|
| FORCED_NATIVE | 9.54 | 37.59 | 4035.45 | 3 |
| USAC | 9.65 | 44.19 | 4714.11 | 3 |

USAC smoke overhead versus forced-native stream: approximately `+6.71 s`
(`+17.9%`) for this two-refine-batch prefix. This is not a full-stream latency
estimate; the controller's accepted/guarded paths and long-run allocation
behavior require an approved full evaluation.

USAC telemetry for the smoke:

- virtual backward passes: `6` (three per refine batch);
- real backward passes: `50` (bootstrap only; both refine batches abstained);
- auxiliary forwards counted: `26`;
- loss-forward evaluations counted: `20`;
- peak allocation: `4714 MiB`, leaving approximately `7.3 GiB` below 12 GB
  nominal capacity.

No OOM, CUDA error, NaN exception, or allocator failure occurred. The accepted
step path was not exercised, so this report does not validate the maximum
latency of strict/native accepted updates or source-anchor halving. That is an
unresolved implementation-coverage item, not a reason to alter the frozen
controller.
