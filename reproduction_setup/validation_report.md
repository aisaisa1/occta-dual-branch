# Phase 1 validation report

Date: 2026-10-08. Repository commit: `4b602be5ca73d1bea51523d2f317f2f90ea49cc2`.

## Overall outcome: PARTIAL

The isolated **doco** environment operates on native Windows with the available RTX 3060. Required technical dependency checks passed. In the subsequent Phases A–C continuation, the exact pretrained checkpoint was downloaded and verified online and offline. Real source images and benchmark assets remain unavailable at the supplied/inspected locations, so scientific runtime checks are **BLOCKED**. Current real-smoke readiness verdict: **BLOCKED**. No benchmark accuracy or reproduction claim is made.

## Test ledger

| Level | Test | Result | Actual evidence / limitation |
|---|---|---|---|
| 1 | Environment identity and isolation | PASS | Python 3.9.23 executable and CONDA_PREFIX match `<repo>/reproduction_setup/.runtime/mamba/envs/doco`; user-site disabled |
| 1 | PowerShell activation helper | PASS | Dot-sourcing activate_doco.ps1 activates the exact prefix; Wand loads and CUDA_VISIBLE_DEVICES is 0 |
| 1 | Primary requirement versions | PASS | Every pinned primary pip version matches (CUDA local wheel tags retained); glitch_this resolved to snapshot 1.0.3 |
| 1 | Conda/pip inventories | PASS | Actual manager/Python manifests exported; pip/setuptools/wheel/Wand versions agree between Conda and Python metadata |
| 1 | `pip check` | PASS | `No broken requirements found.` before and after repair |
| 1 | Python source parsing | PASS | All upstream Python source parses under selected Python 3.9 |
| 2 | torch / torchvision import and pair | PASS | 2.0.1+cu117 / 0.15.2+cu117; compiled CUDA build 11.7; cuDNN 8500 |
| 2 | CUDA available / device | PASS | `True`; RTX 3060, 12,884,377,600 bytes VRAM, compute capability 8.6 |
| 2 | CUDA allocation, deterministic GEMM, synchronize | PASS | 64x64 float32 operation; GPU result compared against CPU at atol/rtol 1e-4; synchronized successfully |
| 2 | torchvision CPU/CUDA extension | PASS | Native NMS returns [0,2] on both CPU and CUDA |
| 2 | torchvision image binary extension | PASS | JPEG encode/decode shape validation passed |
| 3 | Critical third-party dependencies | PASS | All primary library imports plus native KMeans operation and Wand motion blur |
| 3 | All original adaptation modules | PASS | Every `imagenet/method/*.py` module imported, including DOCO, PromptViT, DPCore and all baseline method modules |
| 3 | Vendored RobustBench / data / metrics / builders | PASS | Imported local source paths, not an external pip RobustBench replacement |
| 3 | Both official entry-point imports | PASS | `octta_main`, `octta_closed_main` |
| 3 | Both entry-point `--help` parsers | PASS | Both exit 0; `--cfg`, `--data_dir`, checkpoint/uncertainty args and YACS remaining opts present |
| 3 | Native `micromamba run --cwd imagenet` command | PASS | Official open-set entry point `--help` exits 0 in the intended working directory |
| 3/4 | Corruption preparation imports | PASS | OOD-C generator, both LAION generator drivers, WebDataset preparation and distortion module imported without starting generation |
| 4 | Original CLI/YACS config loading | PASS | Original `load_cfg_from_args` loaded/froze DOCO config, set DATA_DIR, created log and applied original seeding/determinism |
| 4 | Documented short real-data command parsing | PASS (parsing only) | Native original parser accepted one corruption, severity [5], 64 ID / 64 OOD and retained 50 warmup steps; evaluation was not invoked |
| 4 | All supplied method YAML files | PASS | 15 configurations loaded, including two upstream tracked temporary snapshots |
| 4 | Auxiliary evaluation list/map resolution | PASS | Original label map has 1,000 classes; validated Sketch list path resolves |
| 4 | ID/OOD layout resolution | PASS | Original resolver exercised for ImageNet-C sev5 and LAION sev1/3 with all six OOD names; concrete missing paths saved |
| 4 | Dataset image loading, source statistics | BLOCKED | No DATA_ROOT supplied; no real ImageNet/train, metadata/devkit, validation or corrupted benchmark data in inspected locations |
| 4 | Exact pretrained model loading | PASS — checkpoint validation | Original Standard_VITB factory loaded `timm/vit_base_patch16_224.augreg2_in21k_ft_in1k`; SHA-256 matches published LFS checksum; every loaded state tensor matches cached checkpoint; finite [2,1000] CUDA logits |
| 4 | Exact checkpoint offline reload | PASS — checkpoint validation | Separate process with HF_HUB_OFFLINE=1 loaded the original model factory, verified bytes/state tensors and repeated finite CUDA inference |
| 4 | ViDA checkpoint load | BLOCKED | Its original checkpoint default is a nonexistent Linux path; unrelated to DOCO weight loading |
| 4 | Official ViT/PromptViT/DOCO construction | PASS (technical) | Exact ViT-B/16 architecture built with pretrained=False, original DOCO configuration/wrapper/AdamW/DOCO constructor; 6,144 trainable prompt parameters |
| 4 | Six experiment scripts' syntax | PASS | Each independently checked with Git Bash `--noprofile --norc -n`; all exit 0 |
| 4 | Full supplied Bash launcher execution | BLOCKED | Expects Linux-style Conda initialization, unavailable default GPU IDs, and datasets. Same underlying Python entry points are validated with native command context |
| 5 | Technical GPU forward check | PASS (technical only) | Synthetic [2,3,224,224] input, untrained official model; raw features [2,197,768], prompted logits [2,1000], all finite; ~716.60 MiB peak allocated CUDA memory |
| 5 | Real scientifically valid smoke test | BLOCKED | Exact weights now verified; DATA_ROOT unset and real source/metadata plus ImageNet-C/Places365-C missing. No fabricated train_info, adaptation run, metric output or random-data benchmark used |
| Preservation | Scientific source and original environments | PASS | Empty tracked Git diff; additions confined to reproduction_setup |

## Warnings and repaired failures

Initial Wand DLL discovery failed and was repaired using identical environment-local DLL hard links and supported loader variables. The new command logger's CP1252 output issue and export helper's JSON-key assumption were repaired and relevant checks rerun. During staged installation, temporary Pillow/Requests transitives were replaced by their official pins. These failures are recorded, not skipped.

Conda emitted three X11-header overlap warnings, package-script notices and CUDA EULA output. The header overlap is in environment-local development headers; no DOCO custom extension compilation is present, and all native runtime checks passed. No unresolved pip dependency warning remains. Duplicate-variable activation warnings from the wrapper were removed by correcting execution context. WSL status remains absent and is not needed for the tested native path.

The driver reports CUDA capability 13.1; DOCO's tested PyTorch runtime is 11.7. Conda cudatoolkit 11.3.1 remains installed per the primary file. Full batch-64 adaptation VRAM capacity has **not** been established by the two-image technical forward pass.

The checkpoint download emitted Hugging Face's Windows symlink-cache warning. Caching succeeded using ordinary files; no warning suppression, administrator execution or Developer Mode change was applied. The separate offline verification passed. This affects cache storage efficiency, not checkpoint content.

## Phases A–C continuation: exact pretrained checkpoint

Verified 2026-10-08 at 16:22–16:23 UTC+07:00 through the unmodified repository loader:

- Model: `Standard_VITB` -> timm `vit_base_patch16_224`, timm 1.0.3.
- Source: `timm/vit_base_patch16_224.augreg2_in21k_ft_in1k`.
- HF revision: `063c6c38a5d8510b2e57df480445e94b231dad2c`.
- File: `model.safetensors`, 346,284,714 bytes, cached under the repository-local HF_HOME.
- SHA-256: `32aa17d6e17b43500f531d5f6dc9bc93e56ed8841b8a75682e1bb295d722405b`; equals published LFS SHA-256.
- Parameters: **86,567,656**; classifier dimension: **1,000**; model input: **[3,224,224]**.
- Online and separate offline forward checks: **[2,1000], all finite**, synthetic test tensor, **checkpoint validation only**.
- Source preprocessing: Resize(248), bicubic, CenterCrop(224), ToTensor, Normalize(mean=std=(0.5,0.5,0.5)). Benchmark preprocessing in the original evaluator remains CenterCrop(224), ToTensor, with no normalization wrapper. This distinction is documented, not changed.

No real images, source entropy filtering, DOCO adaptation, native benchmark metrics, SOURCE benchmark or K/S/U diagnostics were run. Actual data readiness results are in `data_asset_audit.md` / `.json`.

## Evidence files

- `command_evidence.txt`: raw timestamps, argv, cwd, outputs and exit codes, including failed attempts and repairs.
- `system_evidence.txt`: actual system/GPU/disk/RAM and Python launcher inspection (final collection inside activated doco).
- `validation_results.json`: per-section stdout/stderr and explicit BLOCKED asset checks for this audit.
- `shell_validation_results.json`: six independent syntax results.
- `asset_availability.json`: original dataset resolver paths and existence flags (all checked assets absent).
- `pretrained_model_resolution.json`: exact timm 1.0.3 pretrained model identity/config.
- `checkpoint_validation.json`, `checkpoint_offline_validation.json`, `checkpoint_remote_metadata.json`: actual checkpoint acquisition, published checksum, loaded-state equality and finite forward evidence.
- `data_asset_audit.md`, `data_asset_audit.json`: current target-specific asset audit, bundled-list counts and explicit missing-data boundary.
- `windows_runtime_configuration.json`: identical DLL aliases, hashes, local environment variables.
- `package_manifest.json`, `pip_package_manifest.json`, `pip_install_report.json`: actual packages and installation provenance.
- `environment_verified.yml`, `environment_verified_win64.lock.yml`: final exported packages without absolute prefixes.
- `dependency_version_comparison.md`: full snapshot-versus-selected deviations and explicit snapshot-only omissions.

## Rerun technical checks

From the repository root:

```powershell
. .\reproduction_setup\activate_doco.ps1
python -m pip check
python .\reproduction_setup\validate_phase1.py
```

The original raw technical outputs remain historical Phase 1 evidence. Exact checkpoint validation has since passed separately; current status is reflected in this report and validation_results.json. The setup harness now rechecks the actual acquired checkpoint offline rather than reporting it missing unconditionally. Use `verify_exact_checkpoint.py --offline` (or `validate_phase1.py --section checkpoint`) to revalidate the checkpoint and `audit_data_assets.py` for current real assets. Complete real-data source statistics and original-flow smoke checks before moving to official benchmark reproduction. While assets are missing, next_steps.md gives asset actions rather than a runnable smoke command.
