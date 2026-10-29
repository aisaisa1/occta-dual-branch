# Next steps: assets, original-flow smoke check, then official baseline

Environment outcome: **PARTIAL**. Current Phases A–C readiness verdict: **BLOCKED by missing data**. The exact checkpoint was acquired and verified online/offline; no dataset acquisition, generation, real smoke or benchmark was executed. DATA_ROOT is unset. See data_asset_audit.md for every current target-specific missing path.

## 1. Activate the existing environment

From `C:\Users\s2\cl try\DOCO`:

```powershell
. .\reproduction_setup\activate_doco.ps1
python -m pip check
```

Use GPU 0. The existing environment is at `reproduction_setup/.runtime/mamba/envs/doco`. The activation helper supplies environment-local Wand discovery and model caches. No global Conda initialization is necessary.

For a **fresh checkout only**, after inspecting any existing named environment:

```powershell
py -3.14 reproduction_setup/bootstrap_micromamba.py
$env:MAMBA_ROOT_PREFIX = Join-Path (Get-Location).Path 'reproduction_setup\.runtime\mamba'
& .\reproduction_setup\.runtime\micromamba.exe env list
& .\reproduction_setup\.runtime\micromamba.exe create -n doco -f reproduction_setup/environment_verified_win64.lock.yml --override-channels -c conda-forge -y
& .\reproduction_setup\.runtime\micromamba.exe run -n doco python reproduction_setup/configure_windows_runtime.py
. .\reproduction_setup\activate_doco.ps1
python -m pip check
python reproduction_setup/validate_phase1.py
```

The exact-build Windows export is recommended for recreation of the DLL convention tested here. `environment_verified.yml` is the no-build version export with no machine-specific prefix; both are Windows x86-64 artifacts. Do not run creation over the currently operational doco environment. Re-run the local DLL configuration after recreating packages because Conda exports do not preserve extra hard links.

## 2. Select storage and prepare real data

Set an actual absolute dataset root, for example after arranging the data on D:

```powershell
$env:DATA_ROOT = 'D:\datasets\DOCO'
```

This path is an example and did not exist during the audit. D: had ~464.94 GiB free. Inventory dataset archive and extracted sizes before choosing which benchmark assets to acquire. Large dataset downloads require the user's approval; none was started here.

Follow the official README download sources and retain original filenames/class mappings:

```text
<DATA_ROOT>/
  ImageNet/train/<wnid>/*.JPEG
  ImageNet/val/<wnid>/*.JPEG            # preparation/reference; not read by this target runtime
  ImageNet/ILSVRC2012_devkit_t12.tar.gz   # or correctly generated ImageNet/meta.bin
  ImageNet-C/<corruption>/5/<wnid>/*.JPEG
  PLACES365-C/<corruption>/5/val_256/*
  iNaturalist-C/<corruption>/5/images/*
  SUN-C/<corruption>/5/images/*
  Textures-C/<corruption>/5/images/<class>/*
  NINCO_OOD_classes-C/<corruption>/5/images/<class>/*
  SSB-Hard-C/<corruption>/5/images/<class>/*
```

DOCO's `obtain_src_stat` uses torchvision ImageNet split=train and the original entropy filter to collect 300 source features. Do not substitute a random tensor, arbitrary cached source statistics, or an unrelated dataset. Confirm that torchvision can load its ImageNet metadata and that the training split is complete for the intended source sampling.

### Target-specific missing assets and actions

| Missing asset | Expected location | Exact source / action |
|---|---|---|
| Original ImageNet train | `<DATA_ROOT>/ImageNet/train/<wnid>/*.JPEG` | Obtain `ILSVRC2012_img_train.tar` from https://image-net.org/data/ILSVRC/2012/ILSVRC2012_img_train.tar (authorized ImageNet access), extract both outer archive and per-synset archives into train. Do not leave nested class tar files as image data |
| ImageNet metadata | `<DATA_ROOT>/ImageNet/meta.bin` OR original devkit archive in ImageNet root | Obtain https://image-net.org/data/ILSVRC/2012/ILSVRC2012_devkit_t12.tar.gz ; original MD5 `fa75699e90414af021442c21a62c3abf`; torchvision automatically creates meta.bin when needed. Correct existing metadata is sufficient without archive |
| ImageNet-C | `<DATA_ROOT>/ImageNet-C/<corruption>/5/<wnid>/<listed-file>` | Obtain official archives from https://zenodo.org/records/2235448 ; preserve all original names/hierarchy. The runtime reads first NUM_EX rows of `imagenet/robustbench/data/imagenet_test_image_ids.txt` (50,000 rows), not another sample selection |
| Original Places365 | `<DATA_ROOT>/PLACES365/val_256/*.jpg` | Obtain only `val_256.tar` from official README source https://aistudio.baidu.com/datasetdetail/219760 and extract flat validation images into val_256 |
| Places365-C | `<DATA_ROOT>/PLACES365-C/<corruption>/5/val_256/*.jpg` | Run the original Places-only generator below after the input dataset/root is valid, or supply matching benchmark assets with verified provenance |

Clean ImageNet val images are not an additional runtime prerequisite for DOCO source statistics plus ImageNet-C evaluation; obtain them for clean-reference/preparation work when needed. The source baseline itself does not need ImageNet train or metadata, but the requested smoke validation must also verify DOCO on real data and therefore requires them. Source statistics are recomputed in memory, not loaded from a precomputed file.

After arranging the real input assets (not executed during this audit), generate only Places365-C through the repository-supported function, avoiding the top-level default that attempts all six OOD datasets:

```powershell
. .\reproduction_setup\activate_doco.ps1
$env:DATA_ROOT = 'D:\datasets\DOCO'  # replace with the actual prepared dataset root
micromamba run -n doco --cwd make_C_corruption python -c "from corruption_data_preparation import generate_one_dataset; generate_one_dataset('places365')"
```

This retains the original 15 functions, severity 5, Resize((224,224)), all original filenames, resume behavior and parameters (including batch 128/workers 32). Preserve generator output and source inventory as provenance; generation can be substantial and was not started. No corruption substitution or parameter reduction is implied.

Re-audit assets immediately after they are placed/generated:

```powershell
. .\reproduction_setup\activate_doco.ps1
$env:DATA_ROOT = 'D:\datasets\DOCO'  # or your actual existing root
micromamba run -n doco --cwd imagenet python ../reproduction_setup/audit_data_assets.py --data-root "$env:DATA_ROOT"
```

Do not proceed on the basis of directory names alone. Validate the selected ID files, flat corrupted OOD images, class mapping, metadata, image decoding and real dataset/corruption provenance. Current dataset counts cannot be measured because no configured or located dataset exists.

For LAION-C, use the official released artifacts at `https://huggingface.co/datasets/ekyleyang/DOCO-LAION-C` with the README's ImageNet-LAION-5K and six OOD-L layouts. Track release/file hashes and source provenance. The official evaluation order is `mosaic, vertical_lines, glitched, luminance, geometric_shapes, sticker`; severities are 1 and 3. Local generation is available through the original scripts, but exact generation parity with the authors' unspecified ImageMagick snapshot remains unverified. Generation additionally needs original OOD images and `imagenet_val_tiles.tar` for mosaic/sticker. `prerun_create_webdataset.py` deletes an existing output tar when executed; inspect any existing tar before running that script.

Closed-set extensions require ImageNet-A/R/Sketch in the README layouts. ViDA additionally needs the real checkpoint through `--checkpoint`; its original hard-coded Linux path is absent. This checkpoint is not required for DOCO or the source baseline.

## 3. Exact original model: already cached and verified

Timm 1.0.3 resolves `vit_base_patch16_224` to **`timm/vit_base_patch16_224.augreg2_in21k_ft_in1k`**, with its 1,000-class head. This exact checkpoint was acquired in the current continuation through the original model factory. Cached revision: `063c6c38a5d8510b2e57df480445e94b231dad2c`; SHA-256 `32aa17d6e17b43500f531d5f6dc9bc93e56ed8841b8a75682e1bb295d722405b`; parameters 86,567,656. No DINO or NPZ substitute was used. Recheck the actual file and offline loader with:

```powershell
micromamba run -n doco --cwd imagenet python ../reproduction_setup/verify_exact_checkpoint.py --offline
```

Revision, published checksum, cached filename and complete loaded-state equality are recorded in checkpoint_validation.json and checkpoint_offline_validation.json. Both tests produced finite [2,1000] CUDA logits from a test tensor, labeled checkpoint validation only. The original repository does not pin a HF revision; this recorded cache identifies the exact bytes now used. Use offline execution, as the official launchers do:

```powershell
$env:HF_HUB_OFFLINE = '1'
```

## 4. Real-data smoke: currently BLOCKED

No runnable smoke command is issued because the required real assets are missing. After the target asset audit and provenance checks pass, begin with a small SOURCE diagnostic, then exercise DOCO-specific real-data setup/adaptation as required for smoke completion, before either official 5000/5000 benchmark. A diagnostic may use the first 64 real listed ID images and 64 original shuffled OOD images, batch 16, seed 1 and gaussian_noise severity 5 through the original entry point.

Keep the original source-statistics target/entropy filtering, 50 warmup steps, optimizer, routing, losses and metrics. The diagnostic must actually load both real image groups, verify their mixed stream and finite logits, and compute finite original metrics; DOCO must obtain genuine source statistics and execute without crashing. Such a reduced stream is a smoke test, not an official benchmark result. Create real_data_smoke_report.md with an unambiguous verdict and actual logs/config/paths/metrics only when Phase D is performed. No Phase D work was performed in the current A–C scope.

## 5. Begin the official source baseline after smoke validation

Recommended first official experiment: the source baseline at the official 50% OOD setting, Places365-C, all 15 ImageNet-C corruptions in the original YAML order, severity 5, seed 1, batch size 64 and 5,000 ID / 5,000 OOD samples. From the repository root after activation/data-root setup:

```powershell
micromamba run -n doco --cwd imagenet python octta_main.py `
  --cfg ./cfgs/ood_source.yaml --data_dir "$env:DATA_ROOT" `
  RNG_SEED 1 CORRUPTION.ID_BENCHMARK imagenet_c `
  CORRUPTION.OOD_DATASET places365 `
  CORRUPTION.NUM_OOD_SAMPLES 5000 CORRUPTION.NUM_EX 5000 `
  TEST.BATCH_SIZE 64 OPTIM.DOCO_BETA 0.5 OPTIM.DOCO_PROMPT_NUM 8 `
  SAVE_DIR ../output_imgnetc/ratio_50/source/places365
```

This reproduces one original launch-script condition using its same Python entry point and arguments. It avoids the shell launcher's mismatched Conda locations and GPU ID through execution context. After the source baseline, the corresponding DOCO condition uses `./cfgs/ood_doco.yaml` and `../output_imgnetc/ratio_50/doco/places365`, retaining all original scientific settings and continual corruption order. Do not infer batch-64 adaptation capacity from the two-image technical forward test. Preserve raw logs, configs, package/model/data provenance and exact commit for later comparisons.

Full ratio/severity/OOD/method sweeps are subsequent reproduction work and were not initiated in Phase 1.
