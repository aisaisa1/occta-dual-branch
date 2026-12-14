# PART 19 (RTX 5080): SM15 / TRIADE-FCS

Protocol: `research_integration/strong_method/PROTOCOL_SM15_TRIADE_FCS.md`. It was frozen on the 3060 (main c7c2df3)
before any SM15 number. Read it completely before starting. This prompt only says how to run it on the 5080.

TRIADE-FCS = TRIADE-MLL2 (T-M1, SM13 CONFIRMED) with full-covariance recolouring (FC) of branch A to offline 30k
source statistics. PACE is not changed; it is the comparator. MLL2 stays TRIADE-only.

## 0. Rules

- **Queue.** PART 18 runs first. Do not start any SM15 step while a PART 18 §3 efficiency measurement is running, because
  CPU load distorts timing. Stage 1 is CPU only. It may run during the PART 18 accuracy runs (B1/B2) under
  `nice -n 19` with `OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4`. Stage-2 GPU jobs start only after PART 18
  has finished completely, one GPU job at a time (`gpu_idle` as in `sm13_sm14_chain.sh`).
- **No tuning.** The decision rules, thresholds, FC estimator, source file and arms are fixed by the protocol. If anything
  must change, write an amendment `A15-x` into the protocol, commit it before the affected number exists, and say in the
  summary which numbers had been seen.
- **Do not edit** hash-pinned files (`laion_c/patch.py`, `laion_c/sm_patch.py`, archived runtime, `build_p1*.py`,
  `run_sm*.py`) or frozen harness modules. Intensity 1 is switched **in memory, in new files only**, the way `patch.py` does
  it.
- **Encoding.** LF only for every new or edited text file; check with `grep -c $'\r'` before commit. Commit and push after
  every stage. Push failures are tolerated and retried at the next commit.
- **Data.** Never generate or substitute data. Missing intensity-1 files mean BLOCKED: list them. The OOD-L
  intensity-1 sets were generated locally and cannot be downloaded, so copying them from the 3060 is the user's
  decision.
- **Reporting.** Every result table reports ACC, AUROC and H, never H alone.

## 1. Sync and preflight (CPU)

1. `git pull` on `setup-5080`, then `source research_integration/port_5080/online/env_p11.sh`.
2. Check that `sha256sum research_integration/strong_method/diag/fcs_source_stats_30k.npz` equals
   `9dd99626469ece89085efcd4842833690ff82d6be54687063f38ffafc7c9983e`.
3. Check that the sha256 of each `research_integration/port_5080/p1_samples/laion1_<stream>.npz` equals the value in
   `laion1_LISTS.json`.
4. Inputs for stage 1 must be complete. The analysis reports anything missing, but check first:
   - IN-C: `$VRDD_WORK_ROOT/DOCO_SM/runs/{main,seed2,seed3}/<stream>/{PO_LR,PO_LR_MLL2,PO_LR_ALL}/<NN_corr>/COMPLETE.json`,
     6 streams x 15 domains.
   - LAION-C int 3: `$VRDD_5080_ROOT/work_laion/DOCO_SM/runs/{L_main,seed2_laion,seed3_laion}/...`, 6 x 6.
   - DINOv2: `$DB0_OUT/dinov2_l14_lc/{<stream>,laion_c/<stream>}`.
   - `PACE_FINAL/16_triade_mll2/stage2_per_domain.csv`, used by gate P2.
5. Intensity-1 data inventory, read-only:
   - For each list `laion1_<stream>.npz`, map the `E:\DOCO` prefix to the 5080 data root exactly as `laion_linux`
     does for intensity 3.
   - Count the existing files per stream and domain: 9,984 each, 359,424 in total.
   - Write `PACE_FINAL/19_triade_fcs/I1_INVENTORY.json`. If anything is missing, stage 2 is BLOCKED, but stage 1 still runs.

## 2. Stage 1: stacking check on seen images (CPU)

```
mkdir -p research_integration/port_5080/PACE_FINAL/19_triade_fcs
nice -n 19 env OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 \
  python -B -m research_integration.strong_method.sm15_fcs_analyze stage1 \
  > research_integration/port_5080/PACE_FINAL/19_triade_fcs/stage1.log 2>&1
```

The 3060 FC map costs about 80 ms per 64-sample batch. There are 378 stream-domain-seed units, so expect roughly 2–4 h of
CPU time.

Output: `STAGE1.md`, `stage1_verdict.json`, `stage1_per_domain.csv`. Commit them with the message
`SM15 stage 1: <verdict>`.

- **Gates P1–P5:** a failure gives BLOCKED. Stop and report which gate failed. Do not touch the thresholds.
  - P4 compares the 5080 (T-FCS − T) with the 3060 values within 0.20 H. FC is not bitwise reproducible: eigh round-off
    flips single AUROC pairs, which is expected and is why the tolerance is not 1e-9.
- **STOP:** SM15 is closed with the record "FC does not stack on T-M1". Skip §3 and go to §4.
- **PASS:** stage 2 is authorised by the protocol. Continue with §3.

## 3. Stage 2: held-out LAION-C intensity 1 (GPU, only after stage 1 PASS and PART 18 finished)

### 3a. Amendment A15-L1

Write it into the protocol and commit it **before any intensity-1 number**. It describes exactly how intensity 1 is
switched in memory:
- New files only, for example `laion_c/patch_i1.py`, `laion_c/sm_patch_i1.py`, `port_5080/build_p1_laion1.py`,
  `port_5080/run_sm_laion1_linux.py` and `port_5080/run_stream_laion1.sh`.
- They import the existing patch, then rebind `SEVERITY` (and `FROZEN_CONFIG["severity"]`) to 1. The protocol version
  string becomes `doco-table1-laion-p1-v1-i1`. The lists are `p1_samples/laion1_<stream>.npz`.
- Roots: `VRDD_LAION_P1_ROOT=$VRDD_5080_ROOT/LAION1_P1/P1`, `VRDD_LAION_WORK_ROOT=$VRDD_5080_ROOT/work_laion1`.
  Tags: `L1_main`, `seed2_laion1`, `seed3_laion1`.
- The P1 cache build has no 3060 intensity-1 reference, so the 3060 metric/hash gate (`laion_ref/P1`) is replaced by:
  - (i) the built sample order equals the list (paths and labels identical);
  - (ii) the existing harness gate: A0 seed 1 reproduces the P1 cache logits and routing mask bitwise in a 3-batch smoke,
    and every arm's batch-0 bootstrap matches the cache.
- Every other setting is identical to PROTOCOL_LAION: checkpoint, P1 preprocessing, transported source statistics,
  DOCO hyper-parameters, batch 64, drop_last.

### 3b. Smoke and cost

Places365 domain 0 only:
- P1 build;
- A0 parity smoke (3 batches);
- one batch each of PO_LR, PO_LR_MLL2 (`VRDD_HARNESS=run_sm12`) and PO_LR_ALL;
- DINOv2 on domain 0.

Write `PACE_FINAL/19_triade_fcs/COST_ESTIMATE.json` with seconds per domain per arm and the total GPU hours. Commit it.
Continue without asking unless the total exceeds 30 GPU hours. In that case stop and report.

### 3c. Full run (one GPU job at a time; commit and push after every stream)

1. P1 cache for intensity 1: 6 streams x 6 domains.
2. DINOv2-L lc logits:
   `python -B -m research_integration.port_5080.dino_list_infer --list research_integration/port_5080/p1_samples/laion1_<stream>.npz --name laion_c_i1/<stream>`.
   There is no `--ref`, because no intensity-1 reference exists; the printed agreement value is recorded anyway.
3. Harness arms PO_LR, PO_LR_MLL2 and PO_LR_ALL, seeds 1–3, through the new `run_stream_laion1.sh`, with the same OOM
   retry as `sm13_sm14_chain.sh`. Copy `metrics.json`, `COMPLETE.json`, `batches.csv` and `run_state.json` to
   `port_5080/sm15/runs/laion_c_i1/<tag>/<stream>/<arm>/`.

### 3d. Analysis (CPU)

```
SM15_I1_RUNS=$VRDD_5080_ROOT/work_laion1/DOCO_SM/runs SM15_I1_DINO=$DB0_OUT/dinov2_l14_lc/laion_c_i1 \
  python -B -m research_integration.strong_method.sm15_fcs_analyze stage2
```

Output: `STAGE2.md`, `stage2_verdict.json`, `stage2_per_domain.csv`. Commit them with the message
`SM15 stage 2: <verdict>`.

## 4. Final summary (Indonesian, in the chat and as `PACE_FINAL/19_triade_fcs/SUMMARY.md`)

- Verdict per stage, with every gate value and every rule value (mean, CI95, wins).
- For every arm (PACE, T, T-M1, T-FCS, T-M1-FCS, T-M1-FCDIAG), ACC / AUROC / H for:
  - IN-C sev 5 (5 confirmatory streams);
  - LAION-C int 3;
  - LAION-C int 1, if stage 2 ran.
- Per stream for T-M1-FCS − T-M1 and T-M1-FCS − PACE, in dAUROC and dH, with near-OOD (ssb_hard, ninco) and far-OOD
  shown separately.
- FC cost in ms per batch, and the stage-2 GPU hours.
- Any amendment, with what had been seen before it.
- No job left running; GPU idle.
