# SETUP_5080_REPORT: RTX 5080 evaluation machine (setup stage 2, CPU only)

Date: 2026-11-20. Base commit: `ddb486d`. **No GPU runs and no smoke test were executed at this stage.** The only GPU
work was a sanity check (device capability and one fp32 matmul). No code or harness files were changed.

## 1. Machine

| Item | Value |
|---|---|
| OS | Ubuntu Linux, kernel 7.0.0-43-generic, x86_64 (not Windows) |
| GPU | NVIDIA GeForce RTX 5080, 16303 MiB, compute capability 12.0 (sm_120) |
| Driver | 620.70.06 (nvidia-smi: CUDA UMD 13.5) |
| Repo | `~/work/occta-dual-branch` (ext4) |
| Data disk | `/media/aisya/Data` (NTFS, about 438 GB free) |
| Env | micromamba prefix `~/DOCO/envs/vrdd5080`, Python 3.10.22 (conda-forge) |

GPU sanity check: `torch.cuda.get_device_capability()` = `(12, 0)`. A 2048×2048 fp32 matmul on the GPU vs. float64 on the CPU
gave a max relative error of 7.2e-7.

## 2. Packages

Source of pins: `environment.3060.pip-freeze.txt`. The full 5080 list is in `environment.5080.pip-freeze.txt`
(`pip list --format=freeze`, so packages installed from conda-forge show their version instead of a `file://` URL).
Everything was installed with `pip install --no-deps` using exact pins. `pip check` reports no broken requirements.

Required exact pins, all met: timm 1.0.9, numpy 1.22.4, scikit-learn 1.0.1, Pillow 8.4.0, yacs 0.1.8, safetensors 0.4.5.
scipy is the exception: the 3060 has 1.7.1, the 5080 has 1.7.3 (see below).

### Packages that differ from the 3060

| Package | 3060 | 5080 | Reason |
|---|---|---|---|
| Python | 3.9.23 | 3.10.22 | torch 2.11 for sm_120 |
| torch | 2.0.1+cu117 | 2.11.0+cu128 | torch 2.0.1 has no sm_120 kernels |
| torchvision | 0.15.2+cu117 | 0.26.0+cu128 | matches torch |
| **scipy** | **1.7.1** | **1.7.3** | 1.7.1 has no Python 3.10 build on PyPI or conda-forge (1.7.2 is the first with 3.10 support). Owner approved 1.7.3 (last bugfix release of 1.7). |
| pywin32 | 312 | not installed | Windows only |
| Wand | conda local | not installed | only used to generate corruptions, not used by the harness (per instruction) |
| torch runtime (`nvidia-*-cu12` 12.8.x, cuDNN 9.19.0.56, triton 3.6.0, `cuda-*`) | not in freeze | installed | dependencies of torch 2.11 cu128 |
| pip / setuptools / wheel | not in freeze | 26.2.1 / 78.1.0 / 0.48.0 | env tooling |

### Same version, different installer

scikit-learn 1.0.1, scikit-image 0.18.3, and PyWavelets 1.1.1 have no cp310 wheels on PyPI. They were installed from
conda-forge with the **same version** (owner approved), using `--no-deps` so numpy/scipy from pip were not replaced:

- `scikit-learn=1.0.1=py310h1246948_3`;
- `scikit-image=0.18.3=py310hb5077e9_1`;
- `pywavelets=1.1.1=py310h96516ba_4`.

`ldd` finds no missing shared libraries. Import test passed for torch, timm, sklearn, PIL, scipy, yacs, numpy, skimage,
pywt, and safetensors. A `KMeans(n_clusters=2)` test on CPU also ran correctly.

Note: the 3060 uses Windows builds and the 5080 uses Linux builds. Even with identical versions, compiled code (BLAS,
OpenMP) can differ. This is why the 5080 builds its own P1 cache instead of requiring bit-identity with the 3060 cache.

## 3. Precision (TF32)

Nothing is set. The torch defaults apply: `torch.backends.cuda.matmul.allow_tf32=False` and
`torch.backends.cudnn.allow_tf32=True`. These are the same as the torch 2.0.1 defaults on the 3060, where cuDNN convs
(for example the ViT patch embed) also ran in TF32. Checked in the env: matmul `False`, cudnn `True`. No env override or
sitecustomize. This also needs to go into `PROTOCOL_PARITY_5080.md` once it is written.

## 4. Backbone

- File: `reproduction_setup/.runtime/hf-cache/hub/models--timm--vit_base_patch16_224.augreg2_in21k_ft_in1k/snapshots/063c6c38a5d8510b2e57df480445e94b231dad2c/model.safetensors`
  (gitignored, not committed). `refs/main` → `063c6c38…` so it can be resolved offline.
- Size 346,284,714 bytes, sha256 `32aa17d6e17b43500f531d5f6dc9bc93e56ed8841b8a75682e1bb295d722405b` (**matches**).
- `timm.create_model('vit_base_patch16_224.augreg2_in21k_ft_in1k', pretrained=True)` with `HF_HOME=<repo>/reproduction_setup/.runtime/hf-cache` and `HF_HUB_OFFLINE=1` works:
  86,567,656 parameters, all 152 state-dict tensors are `torch.equal` to the safetensors file, and the CPU forward pass
  produces `[1, 1000]`.

## 5. External artifacts

| Artifact | Location on the 5080 | sha256 | Status |
|---|---|---|---|
| `native_source_prototype.npy` (from `research_integration/port_5080/`) | `/media/aisya/Data/audit/visual_cluster_audit/embeddings/` | `90bec09fa7f633e43a06c2f2483f68197a2a80e4b4840d25df5c94e4ecd5c640` | matches |
| `src_stats_ml.pt` | `/media/aisya/Data/DOCO_SM/` | `2fb04f78cf31a8c5822e6608c61076220d659a3891025403f504b6a3487c726e` | matches |
| `src_stats_n10.pt` | `/media/aisya/Data/DOCO_SM/` | `2ff3aaffe36bf413efc1fcfac85d776e2b265ef73e87564fa270626f04c91f74` | matches |
| P1 cache | not created (per instruction) | – | will be built by the replay runner from the 3060; `p1_samples/` stays in the repo |

There are no E:/D: symlinks. The datasets are being reorganized into `/media/aisya/Data/Dual Branch/data`, and the Linux
launcher will read the data root from an environment variable. An earlier read-only audit (`~/DOCO/reports/dataset_audit_5080/`)
found `PLACES365-C/gaussian_noise/5/val_256` = 36,500 files with 0 `smoke_*` files (on the old root
`/media/aisya/Data/datasets/DOCO`).

## 6. Status after stage 2 (superseded)

Smoke, P1 cache, and parity gate are done: see section 7. `PROTOCOL_PARITY_5080.md` was frozen by the 3060 PC (not by
this machine). The 5080 copy of the artifacts was later replaced by `port_5080/` in the repo.

## 7. Parity: Amendment A2 (5080 as an independent evaluation environment)

Protocol: `research_integration/strong_method/PROTOCOL_PARITY_5080.md`. A1 (3060 source stats), A2 (gates from the 3060
seed ranges), A3 (`TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1`), A4 (seeded generator in the replay loader), and Note N1.
Places365, seed 1, 15 domains, all on the 5080 with 5080 data. 5080 numbers are never mixed with 3060 numbers in a paired table.

### Run history (from failure to the result that counts)
| Step | Result | Cause / action |
|---|---|---|
| Smoke (domain 00) | FAIL vs 3060 (ΔACC −2.04) | source stats re-sampled with a different torch RNG → A1 |
| Smoke A1 | FAIL vs 3060 (ΔACC −1.04) | PLACES365-C regenerated locally + different Pillow decode on Linux → A2 (old tolerances withdrawn) |
| P1 cache build 1 | Sanity PASS (65.58 / 82.36) | later found: extra global CPU RNG draw → cache moved to `P1CACHE_rngbug` |
| Stage B attempt 1 | BLOCKED | `run_sm8.py` `upd` used before assignment → fixed in `e2983c6` |
| Stage B attempt 2 | BLOCKED (after 156/156 bitwise batches) | torch ≥ 2.6 `weights_only=True` → A3 |
| Stage B attempt 3 | BLOCKED (only `rng_torch_cpu_equal` false) | replay loader without generator: +1 global draw per domain (proven on CPU) → A4, cache rebuilt |
| **P1 cache A4 + Stage B + Main** | **PASS** | results below |

Blocked run folders are kept under `$VRDD_WORK_ROOT/DOCO_SM/runs/_blocked_A0_00_{upd_bug,weights_only,rng}`.

### Verdicts
| Gate | Criterion | 5080 | Verdict |
|---|---|---|---|
| **Sanity** (DOCO+P1 seed 1, cache A4) | mean ACC ∈ [64.21, 66.95]; mean AUROC-energy ∈ [79.94, 83.34] | 65.48; 82.35 | **PASS** |
| **Stage B** (A0 seed 1, domains 0–1) | harness bitwise gate per batch + boundary state + ACC equal to the 5080 P1 cache | 156/156 + 156/156 batches; `A0_boundary_equals_P1` true for both | **PASS** |
| **Main** (VRDD-K1 − DOCO-energy, seed 1) | ΔACC > 0; ΔAUROC > 0; ΔH ∈ [1.15, 3.99] | +0.61; +4.20; +2.00 | **PASS** |

The P1 cache with A4 vs. the `rngbug` build: domains 00–03 have bitwise-identical logits. From domain 04 onward the
results differ (max |ΔACC| 0.68 pp). Mean ACC 65.58 → 65.48 and AUROC-energy 82.36 → 82.35. Cross-machine compare_p1
(info, not a gate; `port_5080/PARITY_A_places365.json`): max |ΔACC| 2.00 pp, mean |ΔACC| 0.73 pp, mean |ΔAUROC-energy| 1.43 pp.

### Paired DOCO vs VRDD-K1 (5080, Places365, seed 1; `port_5080/PAIRED_5080_places365_s1.json`)
| | ACC | AUROC | H |
|---|---:|---:|---:|
| DOCO (energy) | 65.48 | 82.35 | 72.82 |
| DOCO (entropy) | 65.48 | 81.32 | 72.42 |
| VRDD-K1 (PO_LR prediction + PO_LR_ALL energy) | 66.09 | 86.55 | 74.82 |
| Δ vs DOCO-energy (gate) | +0.61 | +4.20 | +2.00 |
| Δ vs DOCO-entropy | +0.61 | +5.23 | +2.40 |

**Note:** the 5080 ΔACC of +0.61 is **below the 3060 seed 1–3 range (0.88–1.56)** but passes the Main gate (ΔACC > 0).
ΔH +2.00 is also slightly below the 3060 range (2.15–2.99), but inside the gate [1.15, 3.99]. ΔAUROC-energy +4.20 is inside
the 3060 range (4.12–5.70). This is one seed. Whether the smaller ACC gain is a machine/data effect or seed noise can only
be judged with seeds 2–3 on the 5080.

### Per domain (DOCO = 5080 P1 cache A4; definitions as in `port_5080/paired.py`)
| Domain | DOCO ACC | DOCO AUROC-e | DOCO H | VRDD-K1 ACC | VRDD-K1 AUROC | VRDD-K1 H | ΔACC | ΔAUROC | ΔH | t DOCO / PO_LR / PO_LR_ALL (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 00_gaussian_noise | 61.82 | 73.28 | 67.06 | 60.48 | 79.47 | 68.68 | -1.34 | +6.19 | +1.62 | 76 / 195 / 163 |
| 01_shot_noise | 64.02 | 78.75 | 70.63 | 63.74 | 82.47 | 71.91 | -0.28 | +3.72 | +1.28 | 72 / 186 / 147 |
| 02_impulse_noise | 63.78 | 79.63 | 70.83 | 64.02 | 82.81 | 72.21 | +0.24 | +3.18 | +1.38 | 70 / 148 / 135 |
| 03_defocus_blur | 54.61 | 81.21 | 65.30 | 56.51 | 85.19 | 67.95 | +1.90 | +3.97 | +2.64 | 79 / 240 / 191 |
| 04_glass_blur | 55.37 | 81.80 | 66.04 | 55.55 | 83.69 | 66.78 | +0.18 | +1.89 | +0.74 | 72 / 145 / 146 |
| 05_motion_blur | 58.67 | 81.50 | 68.23 | 60.86 | 86.59 | 71.48 | +2.18 | +5.09 | +3.25 | 71 / 177 / 117 |
| 06_zoom_blur | 58.83 | 80.99 | 68.16 | 59.44 | 86.58 | 70.49 | +0.60 | +5.59 | +2.33 | 70 / 144 / 114 |
| 07_snow | 67.93 | 83.61 | 74.96 | 70.25 | 88.70 | 78.41 | +2.32 | +5.10 | +3.45 | 76 / 172 / 133 |
| 08_frost | 71.17 | 84.88 | 77.42 | 70.69 | 88.37 | 78.55 | -0.48 | +3.50 | +1.13 | 71 / 201 / 189 |
| 09_fog | 72.56 | 84.63 | 78.13 | 73.38 | 88.46 | 80.22 | +0.82 | +3.83 | +2.09 | 72 / 194 / 180 |
| 10_brightness | 80.83 | 87.63 | 84.09 | 80.87 | 91.99 | 86.07 | +0.04 | +4.37 | +1.98 | 71 / 143 / 114 |
| 11_contrast | 66.73 | 84.06 | 74.40 | 67.33 | 89.10 | 76.70 | +0.60 | +5.04 | +2.30 | 71 / 169 / 215 |
| 12_elastic_transform | 62.20 | 82.57 | 70.95 | 60.82 | 86.10 | 71.28 | -1.38 | +3.53 | +0.33 | 72 / 179 / 162 |
| 13_pixelate | 71.88 | 85.70 | 78.18 | 73.80 | 89.38 | 80.84 | +1.92 | +3.67 | +2.66 | 71 / 98 / 190 |
| 14_jpeg_compression | 71.77 | 85.05 | 77.85 | 73.60 | 89.38 | 80.72 | +1.82 | +4.33 | +2.87 | 74 / 107 / 128 |
| **Mean** | **65.48** | **82.35** | **72.82** | **66.09** | **86.55** | **74.82** | **+0.61** | **+4.20** | **+2.00** | 72.6 / 166.5 / 154.9 |

VRDD-K1 ACC > DOCO in 11/15 domains; H > DOCO in 15/15.

### Time per domain (5080 vs 3060)
| Run | 5080 s/domain | 5080 total | 3060 |
|---|---:|---:|---|
| DOCO+P1 (`build_p1`) | 72.6 | 18.7 min | ~260–280 s/domain (A0) |
| A0 harness (domains 0–1) | 159.1 | 5.3 min | – |
| PO_LR | 166.5 | 41.6 min | – |
| PO_LR_ALL | 154.9 | 38.7 min | – |

Peak VRAM reserved by the harness: 4.4–4.6 GiB (A0). The `build_p1` DOCO path is about 3.6× faster than the 3060 A0. Harness
arms are slower than `build_p1` because of per-batch logit capture and the bitwise gates.

## 8. SM10 screen (PROTOCOL_SM10, 5080, Places365, seed 1): REJECT
`PO_LR_EG` vs `PO_LR`, 15/15 domains COMPLETE. The gate is frozen: ΔACC ≥ +0.30 **and** ≥ 9/15 domains won.

| | PO_LR | PO_LR_EG | Δ |
|---|---:|---:|---:|
| Mean ACC (`metrics.json`) | 66.08 | 66.20 | **+0.12** (gate +0.30: fail) |
| Domains won (ACC) | – | 9/15 | gate 9/15: pass |
| Purity of the admitted set (`used & labels>=0`) | 0.693 | 0.792 | higher in 15/15 domains |
| ID recall of the admitted set | 0.655 | 0.780 | |
| Admitted samples per batch | 30.2 | 31.5 | `eg_overlap` with the native mask: 23.8 per batch |

Per-domain ΔACC: +0.10, −0.22, +0.14, +0.66, −1.92, +0.14, +0.64, −0.32, +1.16, +0.18, −0.38, +1.22, +2.40, −1.00, −0.96.
The admitted set is much cleaner, but ACC hardly changes. Result: negative, and VRDD keeps `PO_LR`.

Paired with `--cls-arm PO_LR_EG` (`port_5080/PAIRED_5080_places365_s1_EG.json`): VRDD-EG 66.20 / 86.55 / 74.90 vs
VRDD-K1 66.09 / 86.55 / 74.82 (ACC / AUROC / H), so ΔH = +0.08. Compared with DOCO-energy: +0.73 / +4.20 / +2.08.
`paired.py` ACC for PO_LR is 66.09, while `metrics.json` gives 66.08: the two use different definitions.
The run_sm8 change pulled in during this run did not affect SM10 (Note N2).

## 9. P1 cache for the other 5 streams (5080, DOCO+P1 seed 1)
These were built by `build_p1 --resume` on 2026-11-20 between 16:27 and 17:57, by a chain started from another session.
The sample-ID hash of every domain matches `reference_3060` (`build_p1` also checks the sample list before each run).
Means are over 15 domains; AUROC is energy. A frozen Sanity range exists only for Places365.

| Stream | hash = 3060 | 5080 ACC / AUROC / H | 3060 ACC / AUROC / H | ΔACC / ΔAUROC | time |
|---|---|---|---|---|---:|
| places365 | 15/15 | 65.48 / 82.35 / 72.42 | 65.95 / 80.94 / 72.16 | −0.47 / +1.41 | 18.1 min |
| textures | 15/15 | 65.15 / 85.32 / 72.78 | 65.37 / 84.91 / 72.85 | −0.22 / +0.41 | 17.7 min |
| inaturalist | 15/15 | 65.07 / 96.67 / 77.34 | 65.42 / 97.18 / 77.74 | −0.35 / −0.51 | 17.5 min |
| sun | 15/15 | 64.73 / 92.27 / 75.05 | 65.35 / 92.87 / 75.74 | −0.62 / −0.60 | 17.6 min |
| ssb_hard | 15/15 | 65.33 / 66.49 / 65.51 | 65.79 / 66.16 / 65.74 | −0.46 / +0.33 | 17.9 min |
| ninco | 15/15 | 63.95 / 78.50 / 70.38 | 65.53 / 79.52 / 71.79 | −1.58 / −1.02 | 17.6 min |

H here is the `metrics.json` H (entropy), not the energy H of `paired.py`.

## 10. DB0 stage 0 (PROTOCOL_DB0, 5080): G-CLS fail, G-DET pass (thin), G-ENS info
`dual_backbone/STAGE0_REPORT.txt`, `STAGE0_RESULTS_5080.json` and `META_5080.json` (copied from `$DB0_OUT`). Logits are not
committed. The chain started DB0 inference at 17:57:56, 11 s after the last `build_p1` ended, so there was no overlap.
VRDD reference: Places365 66.09 / 86.55, SSB-Hard 66.38 / 66.50 (ACC / AUROC).

- **G-CLS: fail.** The best source-only ACC is 63.55 (vitl14_clip), which is below the threshold VRDD − 1.0 (65.09 on
  Places365, 65.38 on SSB-Hard).
- **G-DET: pass, only through dinov2_l14_lc.** Its fused AUROC is 69.12 on SSB-Hard (threshold ≥ 67.50) and 86.28 on
  Places365 (threshold ≥ 86.25, a margin of 0.03). vitl14_clip (69.56) and vitl16_augreg (68.25) pass on SSB-Hard, but
  fail on Places365 (83.81 and 84.82).
- **G-ENS (info):** dinov2_l14_lc gives ens-ACC 69.95 (ρ 0.512) and 70.20 (ρ 0.511), that is +3.86 and +3.82. vitl14_clip
  gives 69.09 and 69.28 (ρ 0.572). Before any claim this must be compared with C1, the same-backbone ensemble.
- On SSB-Hard, VRDD AUROC is only +0.01 above DOCO (66.50 vs 66.49).

| Model | params | runtime (2 streams × 15 domains) | s/domain |
|---|---:|---:|---:|
| vitb16_augreg2 | 86.57M | 488.5 s | 16.3 |
| vitl16_augreg | 304.33M | 1402.5 s | 46.8 |
| vitl14_clip | 304.20M | 1784.6 s | 59.5 |
| convnextl_in22k | 197.77M | 971.2 s | 32.4 |
| dinov2_b14_lc | 90.42M | 645.0 s | 21.5 |
| dinov2_l14_lc | 309.49M | 1827.5 s | 60.9 |

Total inference took 119 min, against the protocol estimate of 30–60 min. The VRDD SSB-Hard runs took 26.7 min (PO_LR) and
32.1 min (PO_LR_ALL).
