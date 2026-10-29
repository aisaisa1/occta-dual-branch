# DOCO Phase 1 environment audit

Audit date: 2026-10-08 (local time UTC+07:00). Environment outcome: **PARTIAL**. Phases A–C continuation: checkpoint verified, current real-smoke readiness **BLOCKED by data assets**.

## Repository identity and inspection

- Workspace: `C:\Users\s2\cl try\DOCO`.
- The initial workspace was empty and was not a Git repository. Executed `git clone https://github.com/ekyle0522/DOCO.git .` into this workspace.
- Branch: `main`, tracking `origin/main`.
- Commit: `4b602be5ca73d1bea51523d2f317f2f90ea49cc2` (2026-09-29, `Release generated ID/OOD-L datasets`).
- Initial post-clone tracked status: clean. Final changes are additions under `reproduction_setup/`; upstream tracked files have no diff.
- Read `README.md`, both original environment files, the vendored RobustBench README, configurations, model/adaptation/data/metric entry points, corruption preparation code, and experiment launchers before installing dependencies.
- No `AGENTS.md`, subordinate requirements files, packaging manifests, dedicated test suite, custom C++/CUDA extension sources, or pretrained checkpoints were found in the initial checkout. The continuation subsequently cached the exact checkpoint under reproduction_setup/.runtime. RobustBench is vendored under `imagenet/robustbench`; its historical README mentions Git installation, but the DOCO execution uses the vendored implementation.

### Structure and original execution flow

| Location | Purpose |
|---|---|
| `imagenet/octta_main.py` | Open-set ImageNet-C / LAION-C evaluation |
| `imagenet/octta_closed_main.py` | Closed-set ImageNet-C, LAION-C, ImageNet-A/R/Sketch evaluation |
| `imagenet/conf.py` | argparse, YACS merging, logging, seeds, deterministic PyTorch settings |
| `imagenet/octta_methods.py` | Original method selection, optimizer setup, source-statistics/Fisher setup |
| `imagenet/method/doco.py`, `vpt.py` | DOCO and original prompted ViT |
| `imagenet/octta_data*.py`, `robustbench/loaders.py` | Dataset layout, prescribed ID image list, sampling, loaders |
| `imagenet/octta_metrics.py` | Original scoring/evaluation metrics |
| `imagenet/cfgs/ood_*.yaml` | Official method configurations; 15 YAML files including two tracked temporary snapshots loaded successfully |
| `make_C_corruption/` | Six OOD-C datasets; SciPy/skimage/OpenCV/Wand and bundled frost templates |
| `make_L_corruption/` | LAION synthetic corruption and WebDataset tile preparation |
| root `*.sh` | Three benchmark families and their multi-GPU variants |

Open-set flow: parse/freeze config and seed -> vendored `load_model(..., ThreatModel.corruptions).cuda()` -> original adaptation setup -> for each severity/corruption, load real ID/OOD data -> compute original metrics -> original final summary. Continual state is preserved between corruptions; the first corruption triggers reset. DOCO setup wraps the base ViT, builds its original optimizer, and obtains source statistics from real ImageNet training data before evaluation. No scientific component was changed.

Official DOCO config: `Standard_VITB`, eight prompts, AdamW LR 0.1, weight decay 0.01, 50 warmup steps, beta 0.5, EMA alpha 0.999, pool size 512, source sample target 300, batch size 64. The model factory resolves under timm 1.0.3 to `timm/vit_base_patch16_224.augreg2_in21k_ft_in1k`, not the cached DINO model.

## Actual local machine

| Item | Observed |
|---|---|
| OS / architecture | Windows 11 Home 10.0.26200, x86-64 / AMD64 |
| Shell | Windows PowerShell 5.1.26100.9444 |
| CPU | Intel Core i7-12700K, 64-bit |
| Visible RAM | 33,265,072 KiB (~31.72 GiB); free ~5.57 GiB initially, ~7.34 GiB at final inspection |
| GPU | One NVIDIA GeForce RTX 3060, 12,288 MiB VRAM, WDDM, compute capability 8.6 |
| Driver | NVIDIA 591.86 |
| `nvidia-smi` CUDA capability | 13.1; this is driver capability, not the installed PyTorch runtime |
| Initial C: free | 70,784,172,032 bytes (~65.92 GiB) |
| Final C: free | 59,963,199,488 bytes (~55.85 GiB), includes environment and caches |
| D: free | 499,220,336,640 bytes (~464.94 GiB); root contains only system/recycle directories |
| Existing Python installations | CPython 3.10, 3.12, 3.14, per `py -0p`; initial PATH default 3.14 |
| Existing global ML packages | Python 3.10/3.12: torch/torchvision/numpy not found; Python 3.14: torch 2.14.0+cpu, NumPy 2.3.5, no torchvision; existing torch CUDA unavailable |
| Conda/Mamba initially | No executable on PATH; standard user/system Miniconda, Anaconda and Miniforge locations and `.conda/environments.txt` absent |
| WSL | `wsl --status` and `wsl --list --verbose` reported not installed |
| System CUDA toolkit | No `nvcc` on PATH or `CUDA_PATH`; no system toolkit required by the selected wheels |
| Git Bash | Available at `C:\Users\s2\AppData\Local\Programs\Git\bin\bash.exe`; not initially on PATH |

The driver supports the selected CUDA 11.7 build in practice: allocation, GEMM, deterministic mode, synchronization, CUDA torchvision NMS and an original prompted ViT forward pass succeeded. Existing global Python and other environments were inspected read-only. Package writes and model caches used the workspace-local runtime.

## Official environments: comparison and compatibility

`environment.yml` is the primary source of truth; `environment.lock.yml` is a historical environment snapshot, not a cross-platform solver lock.

| Component | Primary | Snapshot | Selected |
|---|---|---|---|
| Python | 3.9 | 3.9.7, Linux build | 3.9.23, Windows conda-forge build |
| torch | 2.0.1 | 2.0.1 | 2.0.1+cu117 |
| torchvision | 0.15.2 | 0.15.2 | 0.15.2+cu117 |
| Conda cudatoolkit | 11.3.1 | 11.3.1, Linux build | 11.3.1, Windows build; retained |
| Actual torch CUDA | Implicit in wheel | cu11 runtime packages 11.7.99 plus historical cu12 packages | 11.7 bundled in the Windows torch wheel |
| NumPy | 1.22.4 | 1.22.4 | 1.22.4 |
| SciPy / sklearn / skimage | 1.7.1 / 1.0.1 / 0.18.3 | Same | Same |
| Pillow | 8.4.0 | 8.4.0 | 8.4.0 |
| pandas / timm / transformers | 2.3.1 / 1.0.3 / 4.48.1 | Same | Same |
| ImageMagick / Wand | Unpinned Conda dependencies | Not recorded | 7.1.2-31 Q16-HDRI / 0.6.10 |
| glitch_this | Unpinned | 1.0.3 | 1.0.3 |

All version-pinned primary pip requirements were retained. Matching Python 3.9 Windows wheels exist for the old scientific libraries, SentencePiece, PyYAML and OpenCV. Grad-CAM built a pure-Python wheel successfully. No custom compiler or NVCC installation was needed.

Observed package metadata establishes that SciPy 1.7.1 requires NumPy >=1.16.5,<1.23.0, while pandas 2.3.1 on Python <3.11 requires NumPy >=1.22.4. NumPy 1.22.4 satisfies both. torchvision 0.15.2 requires torch ==2.0.1; the selected upstream versions match. Gradio 3.48.0 requires Pillow >=8,<11 and MarkupSafe ~=2.0. Its Jinja2 requirement is **<4.0**, without a >=3 lower bound; no incompatibility of snapshot Jinja2 2.11.3 is claimed. Selected Jinja2 3.1.6 and MarkupSafe 2.1.5 are unconstrained-transitive resolver selections under the primary requirements.

The snapshot contains Linux-specific builds (`ld_impl_linux-64`, `libgcc-ng`, `libstdcxx-ng`, ncurses/readline), Triton 2.0.0, NVIDIA NCCL, and both CUDA 11 and 12 pip runtime bundles. Replaying these Linux binaries on Windows is not viable and is unnecessary for the recommended primary environment. Snapshot-only notebook/development/monitoring dependencies are explicitly inventoried in `dependency_version_comparison.md`. Neither official environment file declares a Git-based dependency. Installing current external RobustBench would change which implementation is used and was not needed.

## Selected strategy and platform findings

Use portable Micromamba 2.9.0 at `reproduction_setup/.runtime/micromamba.exe` with root `reproduction_setup/.runtime/mamba`; create a named Conda environment **doco**. Initial manager environment inspection showed only base, so no existing `doco` was replaced. Conda manages Python, CUDA toolkit, ImageMagick/Wand and supporting DLLs; pip installs the official pinned packages. Compatible numerical transitive versions from the snapshot are constrained explicitly. Remaining unpinned transitive selections are fully exported and compared.

Native Windows is operational for the tested Python/CUDA execution path. Linux/WSL2 is **not required** by the demonstrated imports, architecture, or technical forward path. The supplied Bash orchestration assumes `~/miniconda3` or `~/anaconda3`, a `conda.sh`, and GPU IDs 2/3/9 or multi-GPU assignments 0–9. Those assumptions do not match this machine. Use the same official Python commands via local Micromamba `run --cwd imagenet`, GPU 0, and `--data_dir`/`DATA_ROOT`. All six Bash files passed individual syntax checks; complete launcher execution is blocked by their Conda-layout assumptions and absent assets. No WSL, driver, registry-based ImageMagick installation, or system-wide CUDA change was performed.

Wand's Windows loader expects `libMagickWand...` / `libMagickCore...`, while the Conda DLLs omit `lib`. Environment-local hard-link aliases and `MAGICK_HOME` / `WAND_MAGICK_LIBRARY_SUFFIX` solve discovery without changing DLL bytes or source code. See `compatibility_changes.md`.

## External assets and hard-coded paths

- Scripts default to `/mnt/d/stamp_lib/datasets`; `DATA_ROOT` and explicit `--data_dir` are supported. `conf.py` also contains an unused `/root/data01` config default that the CLI replaces.
- `--checkpoint` defaults to `/mnt/d/stamp_lib/ckpt/vida_vit_cifar_ckpt/imagent_vit_vida.pt`; this is a separate ViDA prerequisite. It is not DOCO's base weight source.
- Source statistics require `ImageNet/train`, ImageNet metadata (`meta.bin`, or the official devkit archive for torchvision to create it), and real source samples satisfying the original entropy filter. Clean ImageNet val images are not read by this target's source-statistics or ImageNet-C runtime paths.
- ImageNet-C evaluation reads `imagenet_test_image_ids.txt` (actually **50,000** paths), then selects the first NUM_EX entries; the official 5,000-entry prefix spans 997 synsets. Its set matches the separate LAION 5k list, but the evaluator does not read that file. Corresponding corrupted OOD data is required. Relative list/map access in `robustbench/loaders.py` requires execution from `imagenet/`.
- LAION evaluation needs six corruptions in the original evaluation order, severity 1/3, and corresponding ImageNet-L/OOD-L. The released Hugging Face DOCO-LAION-C artifacts are the exact documented generated benchmark assets. Regeneration needs original images and `imagenet_val_tiles.tar` for mosaic/sticker.
- Existing user caches contain a DINO ViT, two ViT NPZ files and a ResNet-18 checkpoint. None was substituted or modified. The initial exact augreg2 cache was absent; the continuation downloaded and verified the exact HF model in the repository-local cache (revision/checksum below).
- No dataset root was supplied. The checkout and standard locations `C:\datasets`, `C:\Users\s2\datasets`, `D:\datasets`, `D:\stamp_lib\datasets` were absent; no claim is made about every file elsewhere on C: or in other research repositories.

## Reproducibility impact and limits

Scientific pins and original execution code are preserved. Windows binary builds, BLAS/codecs, Python patch level, unpinned utilities and ImageMagick resolution differ from the historical Linux snapshot. The full before/after inventory is saved; successful technical validation is not evidence of bitwise or benchmark equivalence. ImageMagick/Wand were unpinned and absent from the snapshot, so generated-corruption parity cannot be established from those files alone. Exact pretrained loading now passes; real source statistics, adaptation and metric evaluation remain blocked by data assets. Environment classification is PARTIAL and real-smoke readiness is BLOCKED, not a scientific reproduction claim.

## Continuation A: exact code-to-asset expectations

All paths below are relative to the actual configured DATA_ROOT unless explicitly described as repository/cache paths. DATA_ROOT is currently unset at process, user and machine scopes; no default data location was silently chosen.

| Finding | Exact code path / function or class | Relevant config / variable | Expected format / behavior |
|---|---|---|---|
| Model factory | `imagenet/robustbench/model_zoo/imagenet.py:94–97`, common_corruptions `Standard_VITB` lambda | MODEL.ARCH=Standard_VITB | `timm.create_model('vit_base_patch16_224', pretrained=True)` |
| Actual checkpoint loading | `imagenet/robustbench/utils.py:80–117`, `load_model`; environment `Lib/site-packages/timm/models/_hub.py:171–190`, `load_state_dict_from_hf` | CORRUPTION.DATASET=imagenet, ThreatModel.corruptions; HF_HOME/HF_HUB_OFFLINE | timm HF model.safetensors cache; Standard models return directly, bypassing CKPT_DIR's Standard_VITB.pt path |
| Training/source path | `imagenet/method/doco.py:283–321`, `DOCO.obtain_src_stat`; `imagenet/octta_methods.py:140–161`, `setup_doco` | CLI --data_dir -> DATA_DIR; SRC_NUM_SAMPLES=300 | `ImageNet/train/<wnid>/*.JPEG` via torchvision ImageNet(root=`<DATA_ROOT>/ImageNet`, split='train') |
| Source metadata | environment `Lib/site-packages/torchvision/datasets/imagenet.py:42–65`, `ImageNet.parse_archives`; `load_meta_file`, `parse_devkit_archive` | torchvision META_FILE, ARCHIVE_META['devkit'] | `ImageNet/meta.bin`; absent meta requires original `ImageNet/ILSVRC2012_devkit_t12.tar.gz`, MD5 `fa75699e90414af021442c21a62c3abf` |
| Clean val | Same torchvision module, `parse_val_archive`; README preparation | split='val' only if separately requested | `ImageNet/val/<wnid>/*.JPEG`; preparation/reference asset, not this source+ImageNet-C runtime dependency |
| Source statistics | `imagenet/method/doco.py:283–321`, `DOCO.obtain_src_stat` | SRC_NUM_SAMPLES=300; seed from RNG_SEED=1 | Recomputed every DOCO setup in shuffled batches of 64; entropy < log(1000)/2−1; train_info=(std,mean) kept in memory. No precomputed-file loading option |
| Class mapping / prescribed files | `imagenet/robustbench/loaders.py:18–25,56–62`, `make_custom_dataset`, `CustomDatasetFolder`; `imagenet/octta_data.py:168–169` | num_classes=1000; CORRUPTION.NUM_EX | Repository `imagenet/robustbench/data/imagenet_class_to_id_map.json` and `imagenet_test_image_ids.txt`; first NUM_EX entries used, not a random ID subset |
| ImageNet-C path | `imagenet/octta_data.py:106–127,157–169`, `_resolve_eval_layout`, `_load_with_ood` | DATA_DIR; CORRUPTION.ID_BENCHMARK=imagenet_c, TYPE, SEVERITY=[5] | `ImageNet-C/<corruption>/5/<wnid>/<exact-listed-filename>` |
| Places365 source | `make_C_corruption/corruption_data_preparation.py:487–495,539–564`, DATASET_CONFIGS and CorruptionSaver | DATA_ROOT, DATASET_CONFIGS['places365']['base_folder']='PLACES365' | `PLACES365/val_256/*.jpg`; generator's ImageFolder regards val_256 as a container-class directory, not 365 runtime class labels |
| Places365-C generation | Same file:468–484,587–618,622–686; FULL_CORRUPTIONS, CorruptionSaver.build_output_path/__getitem__, generate_one_dataset | output_dir=PLACES365-C, save_layout='flat', severity hard-coded 5, SKIP_EXISTING=True | `PLACES365-C/<corruption>/5/val_256/<original-filename>`; original Resize((224,224)), corruption function, 224x224 output; preserving input-relative hierarchy supplies val_256 |
| OOD loading / labels | `imagenet/octta_data.py:60–71,130–154,183–209,242–269`, OODImageFolder, _subset_ood_dataset | CORRUPTION.OOD_DATASET=places365, NUM_OOD_SAMPLES, RNG_SEED=1 | Flat immediate images in `PLACES365-C/<corruption>/5/val_256`; labels −1; seed-1 NumPy permutation then capped subset |
| ID/OOD mixing | `imagenet/octta_data.py:219–220,313–325`, ConcatDataset and _build_loader | TEST.BATCH_SIZE, RNG_SEED=1 | Concatenate ID/OOD, seeded torch shuffle, 4 workers, drop_last=True. Individual minibatches need not be exactly 50/50; 5000+5000/B64 drops final 16 stream samples per corruption |
| Metric definitions | `imagenet/octta_metrics.py:134–220,223–229,252–315`, get_metrics, add_hscore_fields, log_* | cfg.num_classes=1000 | ACC; AUC/FPR95/OSCR/AUOSCR for negative entropy, MLS, logsumexp energy, MSP. Native H-score is harmonic mean of ACC and AUC, not a separate threshold-based unknown-rejection accuracy |
| DOCO splitting | `imagenet/method/doco.py:75–124`, _compute_routing_features, _predict_id_mask, _split_batch | OPTIM.DOCO_GMM_POOL_SIZE=512 | Prototype max cosine -> (1−maxcos)*100; 2-cluster KMeans(random_state=0,n_init=10), low-score cluster is predicted ID; no true label used |
| Domain compensation | `imagenet/method/doco.py:139–203,236–281,380–404`, _bootstrap_new_prompt, _refine_existing_prompt, forward_and_adapt; `method/vpt.py`, PromptViT | DOCO_PROMPT_NUM=8, DOCO_BETA=0.5, OPTIM.STEPS=50, LR=0.1, DOCO_EMA_ALPHA=0.999 | Prompted class-token mean/std alignment plus beta-weighted pairwise cosine Frobenius regularization; only predicted ID samples with count>1 adapt; original OOD inference/output merging retained |
| Continual order | `imagenet/octta_main.py:43–86`, evaluate/reset_model_if_needed; cfgs/ood_source.yaml and ood_doco.yaml | CORRUPTION.TYPE, SEVERITY | Original 15-order below; reset on first corruption only, retained state thereafter |

Original sequence (both configs): gaussian_noise -> shot_noise -> impulse_noise -> defocus_blur -> glass_blur -> motion_blur -> zoom_blur -> snow -> frost -> fog -> brightness -> contrast -> elastic_transform -> pixelate -> jpeg_compression.

Expected target hierarchy:

```text
<DATA_ROOT>/
  ImageNet/
    train/<wnid>/*.JPEG
    meta.bin                              # valid metadata, OR original archive below
    ILSVRC2012_devkit_t12.tar.gz
    val/<wnid>/*.JPEG                      # preparation/reference; not required by this runtime
  ImageNet-C/<each-of-15-corruptions>/5/<wnid>/*.JPEG
  PLACES365/val_256/*.jpg                  # preparation input if generating Places365-C
  PLACES365-C/<each-of-15-corruptions>/5/val_256/*.jpg
```

Source baseline setup (`setup_source`) needs no ImageNet train, metadata, or source-statistics files. DOCO setup does. Clean Places365 is not read during evaluation when valid benchmark Places365-C already exists. No separate Places365 synset/class mapping is used for semantic OOD labels.

## Continuation B: exact checkpoint verified

Downloaded through the unmodified original factory, then independently reloaded offline. Source: `timm/vit_base_patch16_224.augreg2_in21k_ft_in1k`; revision `063c6c38a5d8510b2e57df480445e94b231dad2c`; file `model.safetensors`; bytes 346,284,714; SHA-256 `32aa17d6e17b43500f531d5f6dc9bc93e56ed8841b8a75682e1bb295d722405b` matches remote LFS checksum. 86,567,656 parameters, 1,000 outputs, 224x224 input. Every model state tensor matches the cached file. Both CUDA forward checks returned finite [2,1000] logits with a test tensor: checkpoint validation only, not real reproduction.

Verified transform distinction: timm source-statistics transform is Resize(248) bicubic -> CenterCrop(224) -> ToTensor -> Normalize(mean=std=0.5). `octta_data._build_eval_transform` is CenterCrop(224) -> ToTensor only; the Standard_VITB factory returns a bare ViT without normalization wrapper. This is the original execution behavior and was not repaired or changed.

## Continuation C: actual data asset boundary

No DATA_ROOT configured in PowerShell or inside doco. All eight explicit standard candidate locations are absent, including the prior suggested D:\datasets\DOCO and the Windows-resolved original /mnt/d path. The audit did not recursively search other research repositories or the entire C: drive. Bundled class map (1,000 classes), full ID list (50,000 unique paths) and separate LAION list (5,000 paths) exist and were hashed. The first 5,000 ID entries span 997 classes; the first 64 span 63. No class-balancing or list replacement was performed.

`data_asset_audit.md` records every severity-5 ID/OOD directory for the original 15 sequence, expected counts/layouts and exact missing-asset actions. Current verdict: **BLOCKED**. No Phases D–H work was executed.
