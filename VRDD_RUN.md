# VRDD: OCTTA with task-decoupled persistent prompt adaptation

This repository is the DOCO codebase (upstream `ekyle0522/DOCO`) plus our VRDD research harness.
The VRDD code lives under `research_integration/`. The upstream DOCO code is unchanged; VRDD
patches it in memory only.

## Method in one paragraph
DOCO+P1 (ViT-B/16 timm augreg2, 8 prompt tokens, distance routing + KMeans k=2, statistics-alignment loss)
is run as **separate paths**:
- **Classification paths** `PO_LR`: persistent AdamW (lr × 6.5), updated only on routed-ID samples Â.
- **Detection path** `PO_LR_ALL`: updated on **all** samples, scored by energy.
- **Prediction:** mean softmax over K classification paths. **OOD score:** energy of the detection path.

## Where things are
| Path | Content |
|---|---|
| `research_integration/strong_method/run_sm8.py` | Current harness. Arms: `A0` (DOCO+P1), `PO_LR`, `PO_LR_ALL`, `PS_LR` (C3 control), `PO_LR_DP10/20` (SM9) |
| `research_integration/strong_method/run_sm5.py` | Frozen harness that produced all reported VRDD results |
| `research_integration/strong_method/PROTOCOL_SM*.md` | Frozen protocols (written before outcomes) |
| `research_integration/strong_method/RESEARCH_LOG.md` | Full experiment log, including amendments and negative results |
| `research_integration/strong_method/pipeline14.sh`, `pipeline15.sh` | GPU job queues (examples of how runs are launched) |
| `research_integration/strong_method/diag/` | Analysis: `d19_heldout_3seed.py` (paired 3-seed), `d20_c1_control.py` (compute-matched DOCO ensemble) |
| `research_integration/strong_method/artifacts/src_stats_*.pt` | Source statistics (copy to `E:/DOCO_SM/`) |
| `research_integration/laion_c/` | LAION-C wrapper (`run_p1.py`, `run_sm_laion.py`, `PROTOCOL_LAION.md`) |
| `research_integration/{e0028_compat,preprocessing_table1,geo_full_continual,geo_add,geo_full_table1,...}` | Archived runtime + shared libraries the harness imports |
| `research_integration/figures/`, `README_VRDD_PENJELASAN_LENGKAP.md`, `RINGKASAN_PENELITIAN_VRDD_20261118.md` | Figures and write-ups |

## External artefacts (NOT in git; copy or regenerate)
| Expected path | Size | What | How to get |
|---|---|---|---|
| `E:/DOCO/` | large | ImageNet-C, *-C OOD sets, LAION-C (*-L-6k, ImageNet-LAION-5K) | copy from the 3060 PC (use the clean `E:/DOCO`, not `D:/datasets/DOCO`, which has 64 smoke files in Places365-C gaussian) |
| `E:/DOCO_PREPROCESSING/FULL_TABLE1_CLEAN/P1/<stream>/` | 3.2 GB | P1 reference runs (initial state, manifests, per-domain outputs) | copy; required for the hash checks |
| `E:/DOCO_SM/src_stats_ml.pt`, `src_stats_n10.pt` | 76 KB each | source statistics | from `artifacts/` (sha256 `2fb04f78…`, `2ff3aaff…`) |
| `D:/audit/visual_cluster_audit/embeddings/native_source_prototype.npy` | 59 MB | source bank (sha256 `90bec09f…`) | copy |
| timm `vit_base_patch16_224.augreg2_in21k_ft_in1k` safetensors | 330 MB | backbone (sha256 starts `32aa`) | HF cache |

Paths are hard-coded. The simplest option is to mirror the same drive layout.

## Reference environment (3060 PC)
Python (mamba env `doco`), torch 2.0.1+cu117, timm 1.0.9, numpy 1.22.4, scikit-learn 1.0.1.
On RTX 50xx (Blackwell, sm_120), torch ≥ 2.7 with CUDA 12.8 is required. Results are **not bit-identical**
across GPUs or torch versions. All arms in one paired table must come from the same machine. See
`SETUP_5080_PROMPT.md`.

## Example
One process per domain. Domains 0..14 must run in order, because state (prompt, optimizer state) is carried across
domains via the run directory `E:/DOCO_SM/runs/<tag>/<stream>/<arm>/`.
```bash
for i in $(seq 0 14); do
  # DOCO+P1 baseline (A0); VRDD = PO_LR (classification) + PO_LR_ALL (detection)
  python -B -m research_integration.strong_method.run_sm8 --stream places365 --run A0        --seed 1 --tag main --domain-index $i
  python -B -m research_integration.strong_method.run_sm8 --stream places365 --run PO_LR     --seed 1 --tag main --domain-index $i
  python -B -m research_integration.strong_method.run_sm8 --stream places365 --run PO_LR_ALL --seed 1 --tag main --domain-index $i
done
```
Streams: `places365 textures inaturalist sun ssb_hard ninco`. Run from the repository root. See `pipeline14.sh` for the
resume logic (skip domains with `COMPLETE.json`).
