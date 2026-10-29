# Compatibility changes

Date: 2026-10-08. Audited upstream commit: `4b602be5ca73d1bea51523d2f317f2f90ea49cc2`.

## Upstream source and configuration

**No upstream source file, method configuration, launch script, `environment.yml`, or `environment.lock.yml` was changed.** All additions are under `reproduction_setup/`. Git tracked diff is empty. No architecture, losses, optimizer objectives, scoring, routing, thresholds, adaptation, metrics or evaluation protocol was modified.

## Environment-level selections

| Before / original specification | After | Rationale and evidence | Potential impact |
|---|---|---|---|
| Primary Python=3.9; snapshot 3.9.7 Linux | Conda-forge Python 3.9.23 Windows | Same primary minor; Python-3.9 binary wheels installed and all modules parse/import | Platform/Python patch differences; no bitwise-equivalence claim |
| torch==2.0.1, torchvision==0.15.2, implicit wheel runtime | Official 2.0.1+cu117 and 0.15.2+cu117 Windows wheels | Matching upstream pair; CUDA 11.7 is consistent with snapshot cu11 runtime entries; GPU checks passed | Explicit binary/platform selection; upstream numerical code version retained |
| cudatoolkit=11.3.1 | Retained 11.3.1 in environment | Honor primary file; actual torch CUDA comes from the bundled 11.7 wheel | Both runtimes coexist; imports, GEMM and forward checks confirmed the operative torch build |
| Old/unpinned installation tooling | pip 24.3.1, setuptools 75.8.0, wheel 0.45.1 | Python-3.9-compatible tools; installation and Grad-CAM wheel build passed | Installation-only utilities |
| ImageMagick/Wand unpinned, absent from original snapshot | ImageMagick 7.1.2-31 Q16-HDRI, Wand 0.6.10 | Native Conda binary resolution and successful Wand operation/import | Corruption-regeneration equivalence is not established by a library operation; exact released dataset artifacts should be tracked |
| glitch_this unpinned | 1.0.3 | Original snapshot version | No version deviation |
| Unconstrained transitive versions in primary file | Original compatible numerical transitives constrained; others solver-selected | Full inventory and before/after table in `dependency_version_comparison.md`; all primary pins retained; pip check passed | Non-core/platform/codec differences documented rather than hidden |

## Windows DLL discovery repair (Priority 3)

Before: Conda installed `MagickWand-7.Q16HDRI-10.dll` and `MagickCore-7.Q16HDRI-10.dll` in `<doco>/Library/bin`. Wand's Windows API search expects a `lib` prefix (or the separate installer `CORE_RL_...` convention), so imports failed.

After: `configure_windows_runtime.py`, run using doco's Python, adds these hard-link aliases **only in the new local environment**:

```text
MagickWand-7.Q16HDRI-10.dll -> libMagickWand-7.Q16HDRI-10.dll
MagickCore-7.Q16HDRI-10.dll -> libMagickCore-7.Q16HDRI-10.dll
```

`os.path.samefile` verified each alias is the same file, not a rebuilt or modified binary. SHA-256:

- Wand: `227057e2bb91c42c2cae709e5829a249a4a28c7cfe1558fa85ea0556e486f86c`
- Core: `8203b579849929277ff81bf54f755948bb8fed2ca95cd7a1b474ea103f6db488`

The local `conda-meta/state` records `MAGICK_HOME=<doco>/Library/bin` and `WAND_MAGICK_LIBRARY_SUFFIX=-7.Q16HDRI-10`, plus repository-local Hugging Face/torch cache paths and disabled user-site imports. Activation and `micromamba run` supply these variables. No registry edit, monkey patch or library replacement was applied. The helper refuses to overwrite an unrelated alias or existing different environment-variable configuration. A recreated environment must rerun this helper because extra hard links and local state are not represented by a standard package export.

Evidence: initial explicit `wand.image` ImportError, subsequent native motion-blur success, import of `make_C_corruption.corruption_data_preparation`, and final integrated dependency imports.

## Execution compatibility (Priority 1)

- Original launch scripts seek Linux-style user Conda installations and default to unavailable GPU IDs. The validated native command uses local `micromamba run -n doco --cwd imagenet python ...`, retaining the same original Python entry point, arguments, configurations and scientific flow.
- `activate_doco.ps1` initializes Micromamba in the current process, activates the exact local prefix, selects GPU 0 and UTF-8 output. `--data_dir`/`DATA_ROOT` supplies the dataset location through the original supported interface.
- Running from `imagenet/` is deliberate: `robustbench/loaders.py` opens prescribed list/map files using working-directory-relative paths. This was repaired by execution context, not by source path changes.

## New setup artifacts

- `bootstrap_micromamba.py`: portable manager acquisition, checksum evidence, overwrite guard.
- `environment_bootstrap.yml`, `requirements_official_windows.txt`, `constraints_original.txt`: installation recipe preserving all primary scientific pins, selecting CUDA wheels, retaining compatible original numerical transitives.
- `configure_windows_runtime.py`, `activate_doco.ps1`: local DLL discovery and execution configuration.
- `run_command.py`: isolated execution and timestamped raw command evidence.
- `validate_phase1.py`: separate-process environment/CUDA/import/config/technical-forward diagnostics. Uses original DOCO constructor and PromptViT on the exact architecture with **untrained weights and synthetic input explicitly labeled technical only**. It does not supply fake source statistics or evaluate benchmarks.
- `export_evidence.py`: actual Conda/pip exports, package metadata checks, six independent Bash syntax checks, snapshot comparison and system evidence.
- Markdown reports, JSON evidence, exports and `config_validation/`: documentation/results from original config loading. `.gitignore` ignores the large local `.runtime/` and setup bytecode.

The validation JSON describes the audited asset state on this date. Pretrained loading has since passed in the continuation below; remaining blocked data/smoke checks must be completed explicitly after assets are supplied. Rerunning the technical harness alone does not establish reproduction.

## Phases A–C continuation

The exact pretrained checkpoint is now acquired and verified; checkpoint loading is no longer blocked. Added `verify_exact_checkpoint.py` (original factory, remote/local SHA-256, full loaded-state equality, offline recheck, explicitly technical test-tensor forward) and `audit_data_assets.py` (read-only source/metadata/ID/OOD/list/layout inventory). Updated the existing reports and validation ledger to distinguish initial Phase 1 observations from current asset state. The setup-only `validate_phase1.py` now offers a checkpoint section and reruns exact offline validation when an acquisition record exists instead of always emitting its obsolete missing-checkpoint statement; its scientific data/smoke checks remain explicitly unexecuted.

No upstream scientific source, original config, package version or environment variable configuration was changed in this continuation. Data generator and model preprocessing distinctions were documented from code, not altered. No synthetic data was used as benchmark evidence. The only new acquisition is the exact checkpoint in the existing isolated HF cache; the Windows symlink warning is retained in raw evidence. Real data remains BLOCKED.
