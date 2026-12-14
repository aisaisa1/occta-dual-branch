# Part 3, amendment P3A (2026-11-25): Gate 3 FAIL, the harness drops the last 8-sample batch

Status: **approved by the user 2026-11-25 and applied** (P3A-1 in `run_sm_closed_p3.patch_short_last_batch`). The chain
resumes at Gate 3; P1 caches, Source and Gate 2 are unchanged and not rerun. Gates and thresholds are unchanged.

## What was observed
- **Gate 1 PASS:** all 4 datasets. IN-A, IN-R and IN-Sketch each have 5000 samples in 79 batches, and the last batch has
  8 samples. IN-L has 4992 samples in 78 × 64 batches, for each of its 6 domains.
- **Gate 2 PASS:**
  - IN-A smoke run: logits sha256 identical to the full build.
  - Counts: 5000 or 4992 known, 0 unknown, 79 or 78 batches, all matching the native definition.
  - DOCO+P1 seed 1 ACC: IN-A 39.58, IN-R 34.78, IN-Sketch 27.50.
  - IN-L per domain: 27.74 / 24.60 / 30.93 / 36.54 / 6.53 / 4.79.
- **Source:**
  - IN-A 39.90, IN-R 33.96, IN-Sketch 26.28.
  - IN-L: 6.55.
- **Gate 3 FAIL, IN-A.** Run: harness A0, seed 1, domain 0 (`run_sm_closed_p3` → `run_sm8.run`).
  - Bitwise parity passed for batches 0–77, and no GateFailure was raised.
  - The harness ended with `PARTIAL_COMPLETE` (`complete: false`, `batches: 78`) and exit code 0.
  - The 79th batch (8 samples) was never processed, and no ACC or boundary state was written.
  - The run directory was moved to `work_closed_p3/imagenet_a/DOCO_SM/runs/_blocked_rw/main_A0_00_imagenet_a_20261125074639`.
  - The chain stopped there. IN-R, IN-Sketch and IN-L were not run in Gate 3.

## Cause
The frozen harness `research_integration/strong_method/run_sm8.py` assumes every batch has exactly 64 samples:
- `:322` `nb = len(labels) // 64`: 5000 // 64 = 78, so the last batch is never processed.
- `:384` `arrays["labels"] = labels[: nb * 64]`
- `:386` `full = nb * 64 == len(labels)`: 4992 ≠ 5000, so `complete = False`.

Batch slicing at `:333` and `:359` (`[b*64:(b+1)*64]`) and `hguc_e0/update_e0.batches` (`start = batch_id * 64`) already
handle a short final slice correctly. Only the three lines above cut it off.

IN-L is not affected, because its native loader uses `drop_last=True`.

## Fix (approved and applied)
P3A-1:
- **Mechanism:** in `run_sm_closed_p3.py` only, recompile `run_sm8.run` in memory (the same mechanism as `p3_common.patch_runtime`;
  `run_sm8.py` itself is not changed).
- **Replacements**, each required to match exactly once:
  - `nb = len(labels) // 64` → `nb = -(-len(labels) // 64)`
  - `labels[: nb * 64]` → `labels[: min(nb * 64, len(labels))]`
  - `full = nb * 64 == len(labels)` → `full = min(nb * 64, len(labels)) == len(labels)`
- **Effect:** the harness processes 79 batches (78 × 64 + 8), matching native DOCO (`drop_last=False`).
- **Gate 3 coverage:** it then compares the 8-sample final batch bitwise against the P1 cache (logits and mask). It also checks
  the A0 boundary state and ACC (`|Δacc| ≤ 1e-7`) against the cache.
- **Scope:** applies to IN-A, IN-R and IN-Sketch. IN-L does not need it, but the patch is harmless there (4992 is divisible by 64).

The alternative, dropping the last 8 samples from the lists, does not follow the native definition (drop_last=False),
so it is not proposed.
