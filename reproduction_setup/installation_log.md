# Installation log

Date: 2026-10-08. Environment operational; final classification **PARTIAL**.

Raw timestamped arguments, working directories, outputs and exit codes: `command_evidence.txt`. Downloads and hashes: `manager_download.json`, `pip_install_report.json`. Actual inventories: `package_manifest.json`, `pip_package_manifest.json`.

## Initial inspection / acquisition

Executed `git status --short --branch`, `git rev-parse HEAD`, and `git remote -v`; they initially returned `not a git repository` because the supplied workspace was empty. Verified the parent directory and cloned the requested official repository with:

```powershell
git clone https://github.com/ekyle0522/DOCO.git .
```

Inspected the repository and local OS, RAM/disks, Python launcher installations, package inventories, NVIDIA state, Conda/Mamba availability, WSL status and GPU before package installation. Commit: `4b602be5ca73d1bea51523d2f317f2f90ea49cc2`.

## Commands actually used

Commands below were run from the repository root. `run_command.py` uses the existing Python 3.14 only as a process/logging utility; all package installation targets `micromamba run -n doco python`, never global Python. The helper supplies repository-local manager/pip/cache paths.

```powershell
py -3.14 reproduction_setup/run_command.py py -3.14 reproduction_setup/bootstrap_micromamba.py
py -3.14 reproduction_setup/run_command.py reproduction_setup/.runtime/micromamba.exe env list
py -3.14 reproduction_setup/run_command.py reproduction_setup/.runtime/micromamba.exe create --name doco --file reproduction_setup/environment_bootstrap.yml --override-channels --channel conda-forge --dry-run --yes
py -3.14 reproduction_setup/run_command.py reproduction_setup/.runtime/micromamba.exe create --name doco --file reproduction_setup/environment_bootstrap.yml --override-channels --channel conda-forge --yes
py -3.14 reproduction_setup/run_command.py reproduction_setup/.runtime/micromamba.exe run -n doco python -m pip install torch==2.0.1+cu117 torchvision==0.15.2+cu117 --index-url https://download.pytorch.org/whl/cu117 numpy==1.22.4 -c reproduction_setup/constraints_original.txt
py -3.14 reproduction_setup/run_command.py reproduction_setup/.runtime/micromamba.exe run -n doco python -m pip install -r reproduction_setup/requirements_official_windows.txt -c reproduction_setup/constraints_original.txt --report reproduction_setup/pip_install_report.json
py -3.14 reproduction_setup/run_command.py reproduction_setup/.runtime/micromamba.exe run -n doco python reproduction_setup/configure_windows_runtime.py
```

The official Micromamba tarball was fetched over HTTPS from `https://micro.mamba.pm/api/micromamba/win-64/latest`. Download hashes are recorded (not asserted to be externally verified signatures). Installed manager: 2.9.0. The Conda solve installed 99 packages (~766 MB download), including Python 3.9.23 and retained cudatoolkit 11.3.1. Torch CUDA wheel download was ~2.34 GB. Grad-CAM 1.5.5 produced a pure-Python wheel successfully. Every primary environment requirement was installed.

## Failures, diagnoses and corrections

| Observation | Root cause | Smallest correction | Relevant rerun |
|---|---|---|---|
| First dry-run logging helper failed with `UnicodeEncodeError` | Global Python console was CP1252; Micromamba printed Unicode progress symbols | UTF-8 stdout in the new logging helper | Same dry-run command then exited 0; no package transaction occurred in dry-run |
| First torch installation temporarily selected Pillow 11.3.0 and Requests 2.28.1 | Separate torch-index stage resolved these unpinned transitives before the complete primary requirements | Complete official pinned requirements stage restored Pillow 8.4.0 and Requests 2.32.3; Gradio selected compatible MarkupSafe 2.1.5 | Complete install exited 0; subsequent pip check and imports passed |
| `wand.version.MAGICK_VERSION` initially absent, followed by direct `wand.image` ImportError | Wand suppresses its low-level ImportError in version metadata; actual Windows DLL names did not match its search convention | Hard-link aliases to identical existing Conda DLLs, `MAGICK_HOME`, explicit suffix, local environment state | Direct Wand import and motion blur exited 0; OOD-C preparation module import and integrated validation passed |
| Micromamba activation emitted duplicate-variable warnings in the logging wrapper | Helper and local environment activation supplied the same PYTHONNOUSERSITE/HF_HOME/TORCH_HOME values | For local `run`, allow environment state to supply those variables | Integrated validation ran without these warnings |
| First export helper failed with `KeyError: result` | Micromamba 2.9 JSON uses top-level `packages`, not the helper's assumed `result` | Correct one JSON-key lookup in the new export helper | Export, inventory cross-check, individual shell checks and comparison generation exited 0 |
| Initial multi-file `bash -n` command was insufficient to validate every script | Bash treats additional file names as script arguments | Independently execute `bash --noprofile --norc -n <file>` for each of six launchers | All six independently exited 0, recorded in `shell_validation_results.json` |

No source patch, dependency substitution, scientific fallback, or version upgrade of the pinned numerical core was needed. Jinja2/MarkupSafe and other transitive selections differ from the historical snapshot, but they were resolved under the primary file; a nonexistent Jinja2 >=3.0 requirement was not used as a justification. The actual metadata requirements are recorded in command evidence and discussed in the audit.

## Activation verified

```powershell
. .\reproduction_setup\activate_doco.ps1
python -c "import sys,os; from wand.image import Image; print(sys.executable,os.environ['CONDA_PREFIX'],os.environ['MAGICK_HOME'],os.environ['CUDA_VISIBLE_DEVICES'])"
```

Observed executable/prefix: `C:\Users\s2\cl try\DOCO\reproduction_setup\.runtime\mamba\envs\doco\python.exe` / its parent. CUDA device is 0. Only this PowerShell process is initialized by the activation helper; no global shell-profile or execution-policy edit was needed.

## Validation and export commands

```powershell
py -3.14 reproduction_setup/run_command.py reproduction_setup/.runtime/micromamba.exe run -n doco python -m pip check
py -3.14 reproduction_setup/run_command.py reproduction_setup/.runtime/micromamba.exe run -n doco python reproduction_setup/validate_phase1.py
py -3.14 reproduction_setup/run_command.py reproduction_setup/.runtime/micromamba.exe run -n doco --cwd imagenet python octta_main.py --help
py -3.14 reproduction_setup/run_command.py reproduction_setup/.runtime/micromamba.exe env export -n doco --no-builds
py -3.14 reproduction_setup/run_command.py reproduction_setup/.runtime/micromamba.exe list -n doco --json
py -3.14 reproduction_setup/run_command.py reproduction_setup/.runtime/micromamba.exe run -n doco python reproduction_setup/export_evidence.py
git status --short --branch
git diff --exit-code
git diff --exit-code -- environment.yml environment.lock.yml
git rev-parse HEAD
```

`pip check` returned `No broken requirements found.` before and after the environment-local DLL repair. Integrated validation exited 0 with its explicit overall PARTIAL result; individual section results are in `validation_results.json`. Export/inventory checks succeeded. Git inspection showed only `?? reproduction_setup/`; original environment files and all tracked scientific source have no diff.

Finally dry-parsed the documented real-data smoke arguments with the original `conf.load_cfg_from_args` under `micromamba run --cwd imagenet`, asserted 64 ID / 64 OOD and 50 unchanged warmup steps, and exited 0 without invoking evaluation. Exact arguments/output are in `command_evidence.txt`; config parsing produced a second diagnostic log. Final `git diff --check` and tracked `git diff --exit-code` succeeded; local runtime files are ignored by the setup `.gitignore`.

## Remaining warnings and resources

- Conda emitted a transaction notice about package scripts and the CUDA EULA; normal package installation notices, not failed dependencies.
- Conda warned that three X11 header files were already present when linking `xorg-libx11`. These are environment-local header overlaps; DOCO compiles no custom extension. Native runtime/import checks passed. The warning remains part of the installation evidence.
- WSL inspection exits nonzero because WSL is absent. This is a platform finding, not a failure of the validated native environment. Raw Windows `wsl` output contains UTF-16 nulls in the saved combined system output.
- At initial Phase 1, exact weights/data were not downloaded. The Phases A–C continuation below downloaded/validated exact weights; data remains absent and source-statistics, real-data runtime and scientific smoke checks remain BLOCKED.
- `environment_verified.yml` is the actual no-build export with its machine-specific prefix removed and the official CUDA wheel index supplied. It is relocation-friendly for Windows x86-64, not advertised as cross-platform. `environment_verified_win64.lock.yml` retains actual Conda build identifiers. Both require the documented local DLL configuration after recreation.

## Phases A–C continuation (2026-10-08, 16:20–16:34 UTC+07:00)

Reused doco without reinstalling packages. Verified original commit unchanged, DATA_ROOT absent in process/user/machine scope, and GPU still RTX 3060. Read original model/checkpoint factory, both source/DOCO configs, source-statistics code, installed torchvision ImageNet archive/metadata logic, original loaders/mixing/metrics and Places365-C generator.

Executed exact checkpoint acquisition and offline verification:

```powershell
py -3.14 reproduction_setup/run_command.py reproduction_setup/.runtime/micromamba.exe run -n doco --cwd imagenet python ../reproduction_setup/verify_exact_checkpoint.py
py -3.14 reproduction_setup/run_command.py reproduction_setup/.runtime/micromamba.exe run -n doco --cwd imagenet python ../reproduction_setup/verify_exact_checkpoint.py --offline
py -3.14 reproduction_setup/run_command.py reproduction_setup/.runtime/micromamba.exe run -n doco --cwd imagenet python ../reproduction_setup/audit_data_assets.py
```

All commands exited 0; the asset-audit command explicitly returned **BLOCKED**, not a smoke PASS. The audit was rerun after correcting its official-image completeness criterion to the actual first 5,000 selected entries rather than all 50,000 reference entries. No data was generated or downloaded.

Checkpoint source `timm/vit_base_patch16_224.augreg2_in21k_ft_in1k`, revision `063c6c38a5d8510b2e57df480445e94b231dad2c`, model.safetensors size 346,284,714 bytes. Download/initial model verification took ~35.16 seconds; offline verification ~2.40 seconds. SHA-256 `32aa17d6e17b43500f531d5f6dc9bc93e56ed8841b8a75682e1bb295d722405b` matches published LFS checksum. Full state-tensor equality check passed. Parameters 86,567,656; head 1,000; input [3,224,224]; finite [2,1000] CUDA logits in both runs. Test-tensor checks are checkpoint validation only.

Hugging Face emitted its Windows symlink-cache warning. Cache succeeded using ordinary files; no symlink-warning suppression, administrator execution or system setting change was performed. No alternate checkpoint was used. JSON evidence: checkpoint_remote_metadata.json, checkpoint_validation.json and checkpoint_offline_validation.json. Raw outputs and exact arguments are appended to command_evidence.txt.

Data audit: no configured DATA_ROOT, eight explicit candidate locations absent, all required real ID/OOD/source assets unlocated. Bundled ImageNet mapping has 1,000 entries and evaluator list has 50,000 paths; first 5,000 entries are the official ID subset. Current data audit is data_asset_audit.md/.json. Stop at this boundary; no smoke, source benchmark, DOCO benchmark or K/S/U evaluation was started.

Final verification: Python 3.9 `py_compile` succeeded for verify_exact_checkpoint.py, audit_data_assets.py and the updated setup-only validate_phase1.py. Final asset-audit rerun includes the verified checkpoint and bundled files in the asset table and remains BLOCKED. Git diff checks passed; all tracked scientific source/config/environment files remain identical to commit `4b602be5ca73d1bea51523d2f317f2f90ea49cc2`.
