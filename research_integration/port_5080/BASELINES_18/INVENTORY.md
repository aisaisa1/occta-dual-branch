# PART 18 inventory (CPU), RTX 5080, 2026-12-10

Repo at `c7b1bb5`. Native code read only (nothing in `imagenet/` is edited). Data root `/media/aisya/Data/Dual Branch/data`
(`/mnt/data_recovery` is not mounted on this machine; the same read-only disk is at `/media/aisya/Data`).

## Reused PART 10 native runs (not re-run)

`$VRDD_5080_ROOT/K2_PLUGIN/runs/<bench>/<method>/s<seed>/<stream>/` (wrapped runner `k2_plugin/run_native_logits.py`):

| method | B1 IN-C sev 5 s1 | B2 LAION-C int 3 s1 | B3 IN-C s2, s3 |
|---|---|---|---|
| ostta | 6/6 streams × 15 domains | 6/6 × 6 | 6/6, 6/6 |
| eataunient | 6/6 × 15 | 6/6 × 6 | 6/6, 6/6 |
| doco | 6/6 × 15 | 6/6 × 6 | 6/6, 6/6 |

Every domain is complete, finite and order-verified. `sample_id_sha256` is identical across the three methods for all
306 (bench, seed, stream, domain) keys, with 0 mismatches. Stream wall time at s1 Places365: IN-C 12.8 / 13.9 / 17.7 min,
LAION 5.2 / 5.8 / 7.1 min (ostta / eataunient / doco).

## Missing methods: what they need and what they update

Dispatcher `imagenet/octta_methods.py:28-84`; cfgs `imagenet/cfgs/ood_<m>.yaml` (native, unchanged).

| method | setup (file:line) | Update column | source data used (never target) | extra views / forwards | status |
|---|---|---|---|---|---|
| source | `octta_methods.py:87-89` (eval, no adaptation) | – (none) | none | – | ready |
| tent | `octta_methods.py:92-101`; params `method/tent.py:77-82` (norm weight/bias) | Norm | none | – | ready |
| eata | `octta_methods.py:253-261` → `setup_eata_unient` `:264-347`, criterion "ent" | Norm (`eata_unient.py:294-299`, BN+LN) | Fisher: 2000 random images from `ImageNet/train` (`octta_methods.py:278-305`, `torch.randperm`, seeded by RNG_SEED; `conf.py:178` FISHER_SIZE 2000) | – | ready |
| eatacome | `octta_methods.py:180-221` | Norm (`eata_come.py:171-176`) | Fisher: 2000 images from **`ImageNet/val`, clean** (`prepare_test_data`, corruption 'original': `selectedRotateImageFolder.py:198-201`; `set_dataset_size` random.shuffle `:139-145`). Native behaviour, recorded: these are clean ImageNet val images, the same pool the IN-C ID samples are corrupted from (no labels or corrupted target images are used) | – | ready (note) |
| sar | `octta_methods.py:245-250` (SAM + SGD, margin 0.4 ln 1000) | Norm, blocks 9-11 excluded (`method/sar.py:173-181`) | none | 2 forward/backward (SAM) | ready |
| sarcome | `octta_methods.py:164-177` | Norm, blocks 9-11 excluded (`sar_come.py:126-134`) | none | 2 (SAM) | ready |
| dpcore | `octta_methods.py:350-375` | Prompts (`dpcore.py:142`, `[model.prompts]`) | source statistics: `ImageNet/train`, shuffle, SRC_NUM_SAMPLES 300 (`conf.py:177`), low-entropy filter (`dpcore.py:86-113`) | 50 steps on the first batch (`OPTIM.STEPS`) | ready |
| stamp | `octta_methods.py:238-242` (SAM, α 0.8) | Norm (LN; blocks 9-11 excluded, `method/stamp.py:127-160`) | none | 1 + 15 augmented views per batch, built by the loader (`octta_data.py:41-55`, `conf.py:190` NUM_AUG 15) | ready |
| cotta | `octta_methods.py:104-113` | **All** (`cotta.py:173-188` sets requires_grad on every module; `collect_params:146-151`) | none | teacher + anchor + 32 augmented EMA forwards when anchor confidence < 0.1 (`cotta.py:100-110`) | ready (OOM possible) |
| vida | `octta_methods.py:116-137` | Adapters (ViDA low/high-rank, `vida.py:165-172`) | needs ViDA's pretrained ckpt `cfg.TEST.ckpt` (`conf.py:253` default `/mnt/d/stamp_lib/ckpt/vida_vit_cifar_ckpt/imagent_vit_vida.pt`, loaded at `method/vida.py:199-202`, strict) | 10 augmented EMA forwards (`vida.py:115-119`) | **BLOCKED** |

**ViDA BLOCKED.** No ViDA checkpoint exists on this machine. Searched: the default path, `/media/aisya/Data/**`,
`/home/aisya/**`, `/mnt/**` (`*vida*`). The 3060 used `E:/DOCO_CHECKPOINTS/imagent_vit_vida.pt`, which is not present
here. Downloading it needs permission (not given).

Reused methods, for the Update column: ostta Norm (`ostta.py:135-140`), eataunient Norm (`eata_unient.py:294-299`),
doco Prompts (`doco.py:394`; source statistics from `ImageNet/train` 300, `doco.py:311-326`).

## Runner and gates

- Accuracy: `k2_plugin/launch.py --entry wrapped` with `K2P_ROOT=$VRDD_5080_ROOT/BASELINES_18`, so it is separate from
  PART 10. It is resume-safe per stream (a complete STREAM.json is skipped; a failed stream goes to `failures/`).
  The prompt asks for resume at domain boundaries. The wrapper runs a stream in one process, so a stream that breaks
  restarts from domain 0. Native continual state cannot be resumed mid-stream without changing native code.
- Wrapper gate (methods not in PART 10): native `octta_main.py` vs the wrapped runner on IN-C places365 domain 0, with
  identical log lines and verified order. The check is `baselines18/gate18.py`, a copy of `k2_plugin/gate_wrapper.py`
  that writes to `BASELINES_18/gates/`, because the PART 10 file has a fixed output path. That run is also the IN-C
  smoke. A LAION places365 domain-0 wrapped smoke follows → `COST_ESTIMATE.json`.
- Datasets on disk: `Places365-L-6k`, `Textures-L-6k`, ..., and the `*-C` sets used by PART 10 (same loader paths).
