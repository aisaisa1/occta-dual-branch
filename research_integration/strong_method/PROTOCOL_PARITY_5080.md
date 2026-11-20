# PROTOCOL PARITY-5080: is the RTX 5080 (Linux) a valid evaluation machine? (frozen 2026-11-20, before any 5080 result)

## Why bitwise parity with the 3060 is not the gate
Different GPU (Blackwell sm_120), torch 2.11+cu128 instead of 2.0.1+cu117, Python 3.10 instead of 3.9, scipy 1.7.3
instead of 1.7.1. Bitwise equality of logits across these is not expected. The harness's bitwise gates therefore run
**within** the 5080 (against a 5080 P1 cache), and cross-machine agreement is judged by the tolerances below.

## Fixed inputs (identical to the 3060)
- Sample lists and order: `port_5080/p1_samples/<stream>.npz`. Each domain must hash to the 3060 `sample_id_sha256`
  before anything runs. The 14 Places365 smoke images come from `port_5080/places365_smoke` (byte-identical to the 3060 copies).
- Code: repository at the pushed commit. Every GEO-FC/GEO-ADD code, harness, checkpoint and source-bank pin must pass.
- TF32: torch defaults on both machines (`matmul.allow_tf32=False`, `cudnn.allow_tf32=True`). Deterministic algorithms
  on (`cudnn.deterministic=True`, `use_deterministic_algorithms(True)`, `CUBLAS_WORKSPACE_CONFIG=:4096:8`).

## Stage A: P1 cache (DOCO+P1, seed 1), Places365, 15 domains (`port_5080/build_p1.py`, then `compare_p1.py`)
PASS if all hold:
- |ΔACC| ≤ 0.30 pp in every domain;
- mean |ΔACC| ≤ 0.15 pp over 15 domains;
- mean |ΔAUROC-energy| ≤ 0.30 pp over 15 domains.

Also reported, not gated: per-sample prediction agreement, routing-mask agreement, max |Δenergy|, and whether the
INITIAL_STATE prompt and source-statistic hashes equal the 3060 ones.

FAIL → stop. Diagnose (package versions, Pillow decode, deterministic flags) and report; nothing else runs on the 5080.

## Stage B: harness self-consistency on the 5080 (`port_5080/run_sm_linux.py`)
`A0` seed 1, Places365, domains 0–1. The harness's own gate must pass: every batch's logits and routing mask bitwise
equal to the 5080 P1 cache, and boundary state and ACC equal. FAIL → stop.

## Stage C: VRDD transfer check
`PO_LR` and `PO_LR_ALL` seed 1, Places365, 15 domains on the 5080. Compare with `reference_3060/sm_main_places365/`:
- gated, per arm, on the harness's own `metrics.json` (`acc`, `auc`; same definition on both machines):
  |ΔACC| ≤ 0.30 pp in every domain, mean |ΔACC| ≤ 0.15 pp, mean |ΔAUC| ≤ 0.30 pp (`port_5080/compare_runs.py`);
- reported, not gated: the VRDD − DOCO paired differences on the 5080 next to the 3060 values.

## After PASS
The 5080 becomes the evaluation machine. All arms of any paired table are run on the 5080. 3060 numbers stay in the
3060 tables, and the two sets are never mixed.

## Amendment A1 (2026-11-20, after the first 5080 smoke FAILED; tolerances unchanged)
Smoke result: domain 00 outside tolerance. INITIAL_STATE comparison showed that only `source_std_hash` and
`source_mean_hash` differ; the initial prompt, checkpoint and config are identical.
Cause: `DOCO.obtain_src_stat` samples 300 ImageNet-train images through `DataLoader(shuffle=True)` on the global torch
RNG. With the same seed, torch 2.11 produces a different permutation than torch 2.0.1, so the 5080 selected different
source images.
Fix: the 3060 source statistics (`port_5080/source_stats_3060.pt`, extracted from the 3060 P1 boundary state, hashes
d02947c7…/3a958354…, identical for all 6 streams) are loaded instead of re-sampled. The two global-RNG draws of the
native DataLoader iteration are reproduced (verified on torch 2.0.1), so later RNG use is unchanged. This is applied
in both `build_p1.py` and `run_sm_linux.py`. The smoke is rerun; the A1 smoke and the Stage A–C results are the ones
that count.
