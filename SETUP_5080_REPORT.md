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

## 6. Not done yet

- Smoke test, P1 cache build, and parity gate: waiting for the Linux launcher and the revised prompt from the 3060.
- `PROTOCOL_PARITY_5080.md`: not written yet; must be frozen before the parity run.
