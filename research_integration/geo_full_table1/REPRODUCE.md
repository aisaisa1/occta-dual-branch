# GEO-T1 reproduce

Run all commands from the repository root `c:\Users\s2\cl try\DOCO`, using the DOCO interpreter.

```bash
PY=reproduction_setup/.runtime/mamba/envs/doco/python.exe
```

## Prerequisites
- P1 cache `E:\DOCO_PREPROCESSING\FULL_TABLE1_CLEAN\P1\<stream>`
- data root `D:\datasets\DOCO`
- checkpoint and source bank `native_source_prototype.npy` (`90bec09f…`)
- GEO-FC `research_integration/geo_full_continual/runs/main/GEO` (Places365)

All of these are pinned in `FREEZE.json`.

## 1. CPU tests and hash verification
```bash
CUDA_VISIBLE_DEVICES=-1 $PY -B -m research_integration.geo_full_table1.test_table1
CUDA_VISIBLE_DEVICES=-1 $PY -B -m research_integration.geo_full_table1.run_table1 --verify-full
```
After amendment R1, `--verify-full` reports only `summarize_table1.py` as changed (see `AMENDMENT_R1_REPORTING.md`).

## 2. Preflight (GPU, about 35 min)
The step log is `logs/preflight_chain.txt` and the results are in `PREFLIGHT_REPORT.md`. Outputs are in `runs/{equiv,preflight,det1,det2}`. The commands follow this pattern:
```bash
$PY -B -m research_integration.geo_full_table1.run_table1 --run GEO --stream places365 --domain-index 0 --batches 10 --tag equiv
$PY -B -m research_integration.geo_full_table1.run_table1 --run A0  --stream <s> --domain-index 0 --tag preflight
$PY -B -m research_integration.geo_full_table1.run_table1 --run A0  --stream textures --domain-index 1 --tag preflight
$PY -B -m research_integration.geo_full_table1.run_table1 --run GEO --stream textures --domain-index 0 --batches 10 --tag det1   # repeat with det2
```
The `<s>` line runs once for each of textures, inaturalist, sun, ssb_hard and ninco. The domain-1 resume run uses the domain-0 preflight checkpoint.

## 3. Main run (GPU, about 5.5 h, sequential, one process per domain)
Domains 1–14 resume from GEO's own previous boundary.
```bash
for s in textures inaturalist sun ssb_hard ninco; do for i in $(seq 0 14); do
  $PY -B -m research_integration.geo_full_table1.run_table1 --run GEO --stream $s --domain-index $i --tag main || break
done; done
```

## 4. Analysis (CPU)
```bash
CUDA_VISIBLE_DEVICES=-1 $PY -B -m research_integration.geo_full_table1.summarize_table1 --tag main
```
This writes the following files to `results/`:
- `MASTER_TABLE1.csv/.md`
- `STREAM_DELTA_TABLE.csv`
- `CONTINUAL_TRAJECTORY.csv`
- `TABLE1_DECISION.json`

`results/SCORE_SHIFT_DESCRIPTIVE.csv` comes from a separate post-hoc descriptive script, embedded in `MECHANISM_SUMMARY.md` §2. It computes the mean negative entropy on known and unknown images from A0 `samples.npz` and GEO `outputs.npz`.

## Expected results
- **H-score:** A0 72.67, GEO 72.64.
- **Avg ACC:** 65.57 vs 65.00.
- **Avg AUC:** 82.45 vs 83.32.

The run is bitwise deterministic on this machine: RTX 3060, torch/timm as in `INITIAL_STATE.json`.
