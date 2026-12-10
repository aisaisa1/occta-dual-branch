# PART 18 (RTX 5080): all native comparators + efficiency table (memory, time, H) incl. the two-encoder cost

Goal: one table in the format of the DOCO paper's efficiency table, all numbers from this 5080:

| Method | Update | Memory (MB) IN-C / LAION | Time (rel. Tent) IN-C / LAION | ACC (%) IN-C / LAION | AUROC (%) IN-C / LAION | H (%) IN-C / LAION |

**Every result table reports ACC, AUROC and H (all three), never H alone.**

with every native comparator and our systems, and an explicit breakdown of what the second encoder (DINOv2-L) costs.
Also the full per-OOD accuracy table for every comparator (PART 6 section 4, never run on the 5080).

**Researcher decision 2026-12-10.** This prompt is explicit GPU permission for sections 2 and 3 only. One GPU job of ours
at a time. Timing and memory (section 3) only on an IDLE GPU (no other compute process, ours or another user's); accuracy
runs (section 2) may share the GPU as in PART 6 (total VRAM < 14 GiB) and are logged as shared.

**Continue automatically** after each stage report. Stop only on HARD FAIL, BLOCKED (that method only; report and go on)
or a decision outside this prompt.

## 0. Fixed rules (as PART 6 and PART 10)
- Comparators incl. DOCO run NATIVE (A0 transform, native cfg `imagenet/cfgs/ood_<m>.yaml`, native evaluator, no P1, no
  tuning). P1 is part of our method only.
- Do not modify DOCO upstream, `imagenet/method/*.py`, `octta_*.py` or native cfgs. Per-sample logits only through
  `research_integration/port_5080/k2_plugin/run_native_logits.py` (PART 10 wrapper; its 1-domain identity gate already
  passed; re-run the gate once for any method not covered by PART 10).
- Batch size, seed, sample lists and domain order are never changed to make a method fit in memory.
- Labels for evaluation only. 5080 numbers only; never mix with 3060 numbers.
- No downloads without permission (missing checkpoint or source data -> BLOCKED for that method). No deletion; failed runs
  go to `failures/`. /mnt/data_recovery read-only.
- Commit to setup-5080, no npz/pt. Text files LF (check with Python `open(f,'rb').read().count(b'\r\n') == 0`). End commit
  messages with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`
- Commit `experiment_config.yaml` amendment **A18** ("PART 18, researcher decision 2026-12-10, before any number;
  native comparators B1 + B2 seed 1; efficiency protocol of section 3 fixed now") before the first GPU job.

## 1. Inventory (CPU, first)
- Native runs already on this 5080 (PART 10): ostta, eataunient, doco for B1 (IN-C sev 5 seed 1), B2 (LAION-C intensity 3
  seed 1), B3 (IN-C seeds 2-3). Reuse them; do not re-run. Check they are complete (6 streams, 15 / 6 domains) and that
  `sample_id_sha256` is identical across methods.
- Missing methods (expected): source, tent, eata, eatacome (E-COME), sar, sarcome (S-COME), dpcore, stamp, cotta, vida.
- Per method, with file:line: checkpoint (ViDA `cfg.TEST.ckpt`, `conf.py:253`; must exist locally, else BLOCKED), source
  data used (EATA Fisher, SAR / DPCore / OSTTA statistics: path, count, seed; never target data), what is updated
  (Norm / All / Adapters / Prompts, for the "Update" column), extra views (CoTTA, STAMP, ViDA augmentations).
- Write `BASELINES_18/INVENTORY.md`.

## 2. Accuracy runs (GPU; only the missing cells)
- B1 then B2, seed 1, 6 OOD streams, continual (reset only at stream start), 5000 ID + 50% OOD, batch 64, native scripts
  (`imgnetcXratio_octta.sh` / `laioncXseverity_octta.sh` definitions). Resume-safe at domain boundaries; NaN/Inf, sample
  count and hash checks per domain.
- First a smoke (Places365 domain 0) per method -> `BASELINES_18/COST_ESTIMATE.json` (hours per method per tier, idle and
  shared). Report, then continue.
- Order (cheap first): source, tent, eata, eatacome, sar, sarcome, dpcore, stamp, cotta, vida.
- OOM on 16 GB (expected possible for cotta, maybe vida): retry once (spurious OOM). If it still fails, run the accuracy
  job through the gradient-checkpointing launcher (`research_integration/baselines_3060/gc_main.py` contract: identical
  numerics, memory only; prove identity on 1 domain against a plain run of the first 20 batches if plain fits for those).
  The memory cell of that method is then reported as "OOM at 16 GB" (plain) plus the GC number, clearly labelled.
- STAMP: run natively for its OWN metrics (the PART 10 G-lin block applies only to the K2 plug-in, not here).

## 3. Efficiency protocol (GPU idle, fixed now)
Workload identical for every row: stream textures, seed 1, ID benchmark IN-C (domains 00_gaussian_noise -> 01_shot_noise)
and LAION-C (00_mosaic -> 01_vertical_lines). Fresh process per measurement. GPU must be idle before each start (abort and
retry later if not).
- **Time:** wall time of domain 01 only (domain 00 = warm-up, includes model load and source statistics), from the first
  batch fetched to the last metric written; also ms per image. "Time (rel.)" = time / Tent time on the same benchmark
  (as the DOCO table); also report relative to DOCO native.
- **Memory:** (a) PRIMARY, comparable to the DOCO table: peak per-process GPU memory from NVML (pynvml, or
  `nvidia-smi --query-compute-apps=pid,used_memory` sampled every 50 ms), over domains 00 and 01; (b) torch
  `max_memory_allocated` and `max_memory_reserved` (reset at process start). MB = MiB, integers.
- **Repeats:** 3 per row; order rotated (Latin square rows as PART 11 A3); report mean and sd. If one domain of a method
  takes > 20 min, 1 repeat for that method (stated).
- **Comparators:** all 13 native methods (source, tent, eata, eatacome, sar, sarcome, ostta, eataunient, stamp, dpcore,
  cotta, vida, doco) through `run_native_logits.py` with the logit dump OFF if the wrapper has such a switch, else ON for
  every row (stated; same for all).
- **Our systems** through `research_integration/port_5080/online/pace_online.py --cost` (PART 11 A3 harness, domain 01
  from the stored domain-00 boundary; run the same harness for domain 00 first if a LAION boundary does not exist):
  | Row | cost cfg | encoders |
  |---|---|---|
  | DOCO+P1 (ablation, not "DOCO") | A0 | ViT-B |
  | PACE w/o DINOv2 (F+K2) | VIT_K2 | ViT-B |
  | DOCO+DINOv2 | A0_DINO | ViT-B + DINOv2-L |
  | PACE | PACE | ViT-B + DINOv2-L |
  | TRIADE+DINOv2+K2 | see below | 2x ViT-B + DINOv2-L |
  TRIADE: if no single-process harness exists, write `online/triade_cost.py` (new file; PO_LR and PO_LR_ALL branches +
  DINOv2 in one process, same timing and NVML code) and gate it: its logits for domain 01 equal the stored PO_LR /
  PO_LR_ALL runs to 0.0. If that is not possible without touching existing code, report TRIADE as COMPOSED (time = sum of
  measured PO_LR, PO_LR_ALL, DINOv2 rows; memory = sequential max and parallel sum), labelled "composed, not measured".
- **Two-encoder breakdown** (same workload): DINOv2-L inference alone (frozen, batch 64), and PACE - PACE w/o DINOv2,
  DOCO+DINOv2 - DOCO+P1 for time and memory.
- Write `BASELINES_18/efficiency_runs.csv` (row, method, bench, repeat, order, s_domain01, ms_img, nvml_peak_mib,
  torch_alloc_peak_mib, torch_reserved_peak_mib, gpu_idle_check, git_commit, config_hash).

## 4. Tables and figures (CPU)
Script `research_integration/port_5080/baselines18/report18.py` (new). Outputs in `research_integration/port_5080/BASELINES_18/`:
- `TABLE_EFFICIENCY_5080.md` / `.tex`: DOCO-table format (Method | Update | Memory MB IN-C/LAION | Time rel. Tent IN-C/LAION |
  ACC IN-C/LAION | AUROC IN-C/LAION | H IN-C/LAION), rows = 13 native methods, then DOCO+P1, PACE w/o DINOv2, DOCO+DINOv2, PACE, TRIADE+DINOv2+K2. Extra columns:
  encoders, s/domain, rel. DOCO native, memory torch-reserved. ACC is score-independent; AUROC and H: native score as the main value, energy AUROC and
  energy H in extra columns; comparators seed 1; ours seed 1 AND 3-seed mean from TABLES_PART2_5080 (copied, not recomputed; marked).
  Footnote: our rows use P1 preprocessing as part of the method.
- `TABLE_BASELINES_5080.md` / `.tex` and `baselines_per_domain.csv` exactly as PART 6 section 4 (per-OOD ACC / AUROC, avg
  ACC / AUROC / H; native and energy; IN-C and LAION separate; best bold, second underlined).
- Figures (PDF + PNG, publication style, labelled units): F1 H vs time (rel. Tent), F2 H vs memory (NVML MB), each with
  IN-C and LAION panels, our systems highlighted, marker shape = number of encoders; F3 two-encoder breakdown bar (time and
  memory of ViT-B part vs DINOv2 part for DOCO+DINOv2, PACE, TRIADE).
- Paired (descriptive): PACE - DOCO native, PACE w/o DINOv2 - DOCO native, TRIADE - DOCO native, PACE - strongest
  comparator, for ACC, AUROC and H each (seed 1, cluster bootstrap per stream as Part 5).
- Figures F1/F2: one version per metric (ACC, AUROC, H) on the y-axis.

## 5. Queue and report
1. CPU sections 1 and the A18 commit now.
2. GPU: section 2 smokes -> section 3 (efficiency; short, needs idle GPU) -> section 2 full runs B1 -> B2.
   (Efficiency first so the table exists early even if the long accuracy runs take days.)
3. After each stage: done / failed / pending per method, interim table. End: both tables, 3 figures, CSVs, manifest, logs.
   Push to setup-5080. Summary at the end in Indonesian, short.
