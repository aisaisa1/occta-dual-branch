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

## Amendment A2 (2026-11-20, after smoke A1; frozen before any full 5080 run). Replaces the Stage A/C tolerances
Smoke A1 (domain 00 only): INITIAL_STATE identical to the 3060, still ΔACC −1.04 / ΔAUROC-energy +1.87. Remaining
causes: (1) PLACES365-C on the 5080 was regenerated locally (random corruption noise), so all OOD images differ;
(2) Pillow 8.4.0 decodes JPEG differently on Windows and Linux (0/35 identical RGB for byte-identical ImageNet-C files).
DOCO adaptation is chaotic, and 3060 seeds alone move the 15-domain mean ACC by ~0.4. The 0.30 pp per-domain
cross-machine tolerance is therefore not attainable and is withdrawn (design error, not a tuning decision).

New role: **the 5080 is an independent evaluation environment.** Every arm of every reported table is rerun on the
5080 with the 5080 data. 3060 results remain development results and are never mixed with 5080 results. 5080 results
are reported whatever they are; the machine is not chosen after seeing results.

Gates, with ranges from the existing 3060 seeds 1–3 (Places365, `port_5080/paired.py`, DOCO scored with energy):
- **Sanity (DOCO+P1 seed 1 on the 5080, 15 domains):** mean ACC in [64.21, 66.95] and mean AUROC-energy in
  [79.94, 83.34]. These are the 3060 seed ranges (ACC 65.21–65.95, AUROC-energy 80.94–82.34) ± 1.0.
- **Main (VRDD-K1 − DOCO, seed 1 on the 5080):** ΔACC > 0, ΔAUROC > 0, and ΔH in [1.15, 3.99]. The 3060 range is
  ΔH 2.15–2.99 ± 1.0 (3060 ΔACC 0.88–1.56, ΔAUROC-energy 4.12–5.70).
- Stage B (harness bitwise self-consistency on the 5080, A0 domains 0–1) is kept unchanged.

If Sanity fails: stop and diagnose the 5080 data or setup. If Main fails: report it as a machine/data sensitivity of
VRDD's gain, run seeds 2–3 on the 5080 before any conclusion, and change nothing in VRDD because of it.

## Amendment A3 (2026-11-20, Stage B)
Stage B, A0 domain 0: all 156 per-batch bitwise gates passed (logits and routing mask identical to the 5080 P1 cache).
The final A0 boundary check then failed, because torch ≥ 2.6 defaults to `torch.load(weights_only=True)` and rejects
the numpy scalars in our own `boundary_state.pt` (`run_e0028.py:81`; the same applies to `_runtime_*.py:559` when
domain 1 resumes). Fix, without editing code: `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1` in `env_5080.sh` restores the
torch 2.0.1 default for calls that do not pass `weights_only`. Only files written by our own runs are loaded this way.

## Amendment A4 (2026-11-20, Stage B, port bug)
Stage B, A0 domain 0: 156/156 bitwise batch gates passed again; the boundary check failed only on the torch CPU RNG
state. Cause (proven on CPU by the 5080): the replay DataLoader in `build_p1.py` had no generator, so its iterator
base seed was drawn from the global CPU RNG once per domain; the native `_build_loader` uses `generator=g`
(seed RNG_SEED). Fix: the replay loader gets the same seeded generator (verified on torch 2.0.1: the global RNG is
then untouched, as with the native loader). The 5080 P1 cache is rebuilt and the Sanity gate re-checked.
Logits were bitwise identical in all 156 batches, so the earlier Sanity numbers are expected to stay the same.

## Note N1 (2026-11-20, during the Stage C / A2 run; no effect on the gate)
While `places365` `PO_LR`/`PO_LR_ALL` seed 1 was running, `env_5080.sh` (local, not committed) got two additional lines
for the CIFAR pilot: `CIFAR_ROOT="/media/aisya/Data/Dual Branch/data"` and `DOCO_DATA_ROOT="$VRDD_DATA_ROOT"`. They are
additions only. No existing variable was changed, and the VRDD harness (`port_5080/run_sm_linux.py`, `linux_paths.py`)
does not read either variable. The running chain had sourced `env_5080.sh` before the change. `git pull origin main`
(new `run_sm_linux.py`/`paired.py`) was done only after `PO_LR_ALL` domain 14 had finished.

## Note N2 (2026-11-20, during the SM10 run; no effect on SM10)
At 16:11 `git pull origin main` (merge 9f4fd7c) brought in commit 0bdd8c7, which changes `strong_method/run_sm8.py`
(5 added lines, applied only when `upd == "PS_LR"`: a fresh native AdamW is placed in the boundary before saving). The
SM10 run `places365` `PO_LR_EG` seed 1 was in progress at that time. SM10 runs with `VRDD_HARNESS=run_sm10`, and
`run_sm10.py` (with `geo_full_continual.run_geo` and `geo_add.run_add`) does not import `run_sm8`, so the changed file was
never loaded by SM10. The later `ssb_hard` `PO_LR`/`PO_LR_ALL` runs of the DB0 chain use `run_sm8` with the fix, but the
changed branch is not taken for these arms.
