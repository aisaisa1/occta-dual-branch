# PART 12 (RTX 5080): SM12 ML-late screen (PROTOCOL_SM12_MLLATE.md, frozen 1249b21)

Question: does adding the CLS moment terms of ViT blocks 10-11 to DOCO's native layer-12 alignment term raise the ACC
of F = PO_LR, without lowering PACE H (F + K2 + DINOv2)? Arms PO_LR_MLL3 (layers 10, 11, 12) and PO_LR_MLL2 (11, 12),
Places365 dev, seed 1, 15 domains. Reference = the existing 5080 PO_LR seed-1 run (no re-run).

**GPU permission:** this prompt is explicit GPU permission ONLY for the two SM12 arms in section 2, and only after the
PART 10 GPU work has finished (no PART 10 job running or queued). One GPU job at a time; `sm12_screen.sh` waits while
any compute process is on the GPU. Everything else is CPU.

Reply briefly in Bahasa Indonesia. Continue automatically after each stage report; stop only on BLOCKED / FAILED or a
decision outside this prompt.

## 0. Fixed rules
- Do not edit `run_sm12.py`, `run_sm11.py`, `imagenet/method/*.py` or the protocol. `run_sm12.py` must equal the
  output of `make_run_sm12.py` (unit test M0). No retuning, no third arm, no other stream or seed in this part.
- Labels for evaluation only. 5080 numbers only; never mix with 3060 numbers.
- No deletion; failed run directories go to `$VRDD_WORK_ROOT/_blocked_rw/`. Do not fix harness code yourself: on any
  failure stop and report.
- Commit to setup-5080, no npz/pt. Text files LF (check with Python `open(f,'rb').read().count(b'\r\n')`; `grep -c $'\r'`
  can miscount). End commit messages with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`
- Commit `experiment_config.yaml` with amendment **A12** ("PART 12, researcher decision 2026-12-05, before any number;
  SM12 ML-late screen per PROTOCOL_SM12_MLLATE.md (frozen 1249b21): arms PO_LR_MLL3 / PO_LR_MLL2, Places365 seed 1;
  selection = higher mean F ACC; PASS = dACC >= +0.50 and >= 9/15 domains, no domain < PO_LR - 5 pp, PACE H >= PO_LR
  PACE H - 0.10") before the first GPU job.

## 1. Preparation (CPU)
1. `git pull origin main` (merge into setup-5080). Read `research_integration/strong_method/PROTOCOL_SM12_MLLATE.md`.
2. `source research_integration/port_5080/env_5080.sh`.
3. `grep -c run_sm12 research_integration/port_5080/run_sm_linux.py` >= 1.
4. Gate T3: `sha256sum "$VRDD_WORK_ROOT/DOCO_SM/src_stats_ml.pt"` must be
   `2fb04f78cf31a8c5822e6608c61076220d659a3891025403f504b6a3487c726e`. If the file is missing or differs: BLOCKED, stop,
   report (do not regenerate it; the 3060 file is the reference).
5. Unit test (CPU):
   `CUDA_VISIBLE_DEVICES=-1 SM12_SRC_ML="$VRDD_WORK_ROOT/DOCO_SM/src_stats_ml.pt" SM12_CKPT=<local path of
   vit_base_patch16_224.augreg2_in21k_ft_in1k model.safetensors> python -B -m research_integration.strong_method.sm12_unit_test`
   -> must print `ALL PASS`. Checkpoint sha256 must be the pinned one used by the harness (R.PINS["checkpoint"]). If
   the checkpoint is not available as a file: record it and continue (the harness batch-0 parity gate still applies).
6. Reference inputs present: `$VRDD_WORK_ROOT/DOCO_SM/runs/main/places365/PO_LR/` with 15 COMPLETE.json, the IN-C P1
   cache for places365, and the DINOv2-L lc logits `<DB0_OUT>/dinov2_l14_lc/places365/<domain>.npz` (15 files; same
   root as used by `tables_part2.py`). Missing: BLOCKED, stop.
7. Analyzer gate dry run (CPU, before the GPU): `python -B -m research_integration.strong_method.sm12_analyze` must
   print `gate_vs_tables_part2_max_abs_diff` <= 1e-9 (PO_LR PACE rows == tables_part2 'F+K2+DINOv2') and both arms
   `complete: false`. Otherwise BLOCKED.
8. `nvidia-smi`: report what is running. Do not stop other processes.

Stage report 1: T3, unit test, inputs, analyzer gate.

## 2. Run (GPU, background; ~2 x 15 domains)
```
nohup bash research_integration/port_5080/sm12_screen.sh > research_integration/port_5080/logs/sm12_screen.out 2>&1 &
```
Progress: `research_integration/port_5080/logs/sm12_chain.txt` and `logs/pipeline.txt`. The script re-checks T3, waits
for a free GPU, runs MLL3 then MLL2 through `run_stream_linux.sh` (VRDD_HARNESS=run_sm12), then `sm12_analyze`.
Check after domain 0 of MLL3: COMPLETE.json present, batches.csv has `loss_terms` with 3 values per refine batch,
batch-0 parity gate passed (run_state.json). Report that line, then keep waiting.

## 3. After `SM12 COMPLETE`
Report from `research_integration/strong_method/SM12_REPORT.json`:
- PO_LR: F ACC, F+K2 H, PACE (F+K2+DINOv2) ACC / AUROC / H;
- per arm: F ACC mean, dacc_mean, domains_up/15, min_dacc, collapse, F+K2 dH, PACE dH and PACE_domains_up/15,
  loss_terms_mean and prompt_norm_end at domains 0 / 7 / 14, runtime_s_mean, peak_gib;
- `selected`, `a`, `b`, `c`, `PASS`.
Commit `SM12_REPORT.json`, `logs/sm12_chain.txt`, `logs/sm12_screen.out` and the metrics.json / COMPLETE.json /
batches.csv of the SM12 runs (no npz/pt) to setup-5080, push, stop. No held-out stream or seed 2-3 without a new
amendment from the researcher (PASS or not).

If FAILED / BLOCKED: stop, paste the tail of the failing domain log and the `failure` field of its run_state.json.
