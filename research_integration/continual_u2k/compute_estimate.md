# Compute Estimate — Continual U→K A/B/C

All figures measured from this machine's artifacts; no new GPU work was
performed for this audit.

## 1. Environment, weights, data (verified present)

| item | value | evidence |
|---|---|---|
| Python | `C:\Users\s2\cl try\DOCO\reproduction_setup\.runtime\mamba\envs\doco\python.exe` (3.9.23, micromamba env `doco`) | env inventory; `run_doco_benchmarks.ps1:15` |
| torch / timm / sklearn | 2.0.1+cu117 / 1.0.3 / present | `python -c` probe this audit |
| GPU | NVIDIA RTX 3060, **12 GB** VRAM | probe |
| Checkpoint | timm `vit_base_patch16_224.augreg2_in21k_ft_in1k` under `reproduction_setup/.runtime/hf-cache` (`model.safetensors`, 346,284,714 B); loaded offline (`HF_HUB_OFFLINE=1`) | `validation_report.md:64`; hf-cache inventory |
| Required env vars | `HF_HOME=...\.runtime\hf-cache`, `TORCH_HOME=...\.runtime\torch-cache`, `DATA_ROOT=D:\datasets\DOCO` | `command_evidence.txt:885-886`; `run_doco_benchmarks.ps1:18` |
| Data | `ImageNet/train`, `ImageNet-C`, `PLACES365-C`, `NINCO`, `NINCO_OOD_classes-C` (all 15 corruptions sev5 in the three C roots); NINCO supports/tests per `manifests/novel_classes.json` | directory inventory |
| Disk for artifacts | ~10–60 MB per method run (preds/scores/masks, not full logits; optional float16 logits ~22 MB/run) | size arithmetic |

## 2. Measured runtime anchors (live DOCO adaptation, this machine)

| scope | wall time | peak GPU | source |
|---|---|---|---|
| One full cell 5000 ID + 5000 OOD, batch 64, live adaptation | 288.0 s stream (+9.6 s build) | 4467 MiB | instrumented gaussian cell, `final_comparison.md:129` |
| One full cell, brightness | 293.2 s | — | `p2_replication.md:19-23` |
| Model build incl. `obtain_src_stat` | ~10 s | — | `instrumentation_equivalence.md` |
| Smoke-scale cell 512+512 | ~61 s stream | 4091 MiB | `instrumentation_equivalence.md` |
| Panel feature extraction, 935 images | ~35 s GPU | — | `gap_falsification.md` (context) |

## 3. Projected cost of the frozen protocol

| stage | computation | estimate |
|---|---|---|
| Smoke (A/B/C, 2 domains × (512 ID + 512 U + 32 novel)) | 3 × 2 cells ≈ 6 × ~60 s + builds | **~8 min GPU** |
| Prototype init + head expansion (B/C each) | 50 support forwards + Linear swap | < 5 s each |
| Main Domain 0 (10,000 → 9,984) | ×3 methods | 3 × 288 s ≈ 14.4 min |
| Main Domain 1 / 2 (10,885 → 10,848 each) | ×3 methods | 3 × 2 × ~310 s ≈ 31 min |
| Evaluation/metrics/serialization | CPU | < 2 min |
| **Total** | smoke + one development run | **≈ 55 min GPU wall; peak ≤ 4.5 GB of 12 GB** |

Memory headroom is ≥2.5× measured peak. No training, no full 15-cell
benchmark, no AnaNC/OFCL/VLM work. If the projected run exceeded the
budget, execution must stop and report (protocol rule); nothing in the
estimate suggests that risk.

## 4. Minimal implementation (files under `research_integration/continual_u2k/`)

| file | role | LOC order |
|---|---|---|
| `stream.py` | 3-domain chronological stream builder + acquisition-position metadata; reuses `octta_data` helpers by import | ~150 |
| `expanded_doco.py` | `ExpandedDOCO(doco.DOCO)` with prototype-slice routing (B: `W0`, C: full) and prototype rule | ~120 |
| `runner.py` | A/B/C execution, per-sample records, state digests, hashes, `execution.json` | ~250 |
| `evaluate.py` | group metrics + official-style metrics + CSV | ~150 |
| `smoke.py` | shortened-count driver writing `smoke_test_report.json` | ~80 |

No file in `imagenet/`, `reproduction*/`, `research/`, or prior
`research_integration/` outputs is modified. Original checkpoints and
result logs are read-only inputs.

## 5. Minimal commands (for a future authorized execution; not run now)

```powershell
$repo = 'C:\Users\s2\cl try\DOCO'
$py   = "$repo\reproduction_setup\.runtime\mamba\envs\doco\python.exe"
$env:HF_HOME   = "$repo\reproduction_setup\.runtime\hf-cache"
$env:TORCH_HOME= "$repo\reproduction_setup\.runtime\torch-cache"
$env:HF_HUB_OFFLINE = '1'; $env:TRANSFORMERS_OFFLINE = '1'

# smoke (~8 min)
& $py -B "$repo\research_integration\continual_u2k\smoke.py" --tag smoke1

# one development run (~45 min; unique run dir auto-created)
& $py -B "$repo\research_integration\continual_u2k\runner.py" --methods A B C --tag main1
```

Hard per-process guard: abort if projected stage time exceeds 2× the
measured anchor for that stage size (288 s per 10k-sample domain).

## 6. Cost-effectiveness notes

- Reuse, no reruns: official gaussian/brightness baselines and the
  instrumented caches stay untouched; the new run generates only its own
  artifacts.
- Full logits need not be stored per sample for the primary metrics
  (argmax + scores suffice); storing float16 1010-way logits for
  ~31k×3 samples ≈ 190 MB total remains optional and within disk reason.
- Caching raw features across A/B/C is **not** permitted for stream
  batches (adaptation is causal and condition-dependent); only the
  50-image support features are computed once per method at the
  acquisition event.
