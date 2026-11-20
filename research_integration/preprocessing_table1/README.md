# FULL DOCO CVPR 2026 Table 1 harness (A0 vs P1)

Runs the native OCTTA/DOCO evaluation pipeline for the frozen Table 1 protocol and
exports the four-row paper table (published reference, A0 measured, P1 measured,
P1-A0 paired deltas). This package never changes the upstream model, loss, routing,
optimizer, or evaluator; the only arm difference is the target image transform:

- **A0 Native**: `CenterCrop(224) + ToTensor` -> `[0,1]` (upstream default).
- **P1 Preprocessing corrected**: A0 plus exactly one `Normalize(0.5, 0.5, 0.5)`.

## Files

| File | Role |
|---|---|
| `protocol.py` | Frozen constants, metric formulas, table columns, published references |
| `artifacts.py` | Atomic writes and SHA256 helpers |
| `path_util.py` | Sample-path resolution for official loaders |
| `preflight.py` | Static non-GPU preflight (manifests, counts, transforms, hashes, A0 reuse gate) |
| `runtime.py` | Native stream runner, boundary checkpoints, exact resume, artifact validation |
| `runner.py` | CLI for one arm |
| `aggregate.py` | Seven export artifacts from validated domain/stream markers |
| `test_*.py` | 19 unit tests (protocol, resume/atomicity, DataLoader order contract, aggregator) |
| `../../run_doco_table1.ps1` | PowerShell entry point for runs |
| `../../aggregate_doco_table1.ps1` | PowerShell entry point for tests + aggregation |

## Environment

Python interpreter (no separate install needed):

```powershell
$Python = "C:\Users\s2\cl try\DOCO\reproduction_setup\.runtime\mamba\envs\doco\python.exe"
```

Defaults: dataset root `D:\datasets\DOCO`, output root `D:\DOCO_PREPROCESSING\FULL_TABLE1`.

## Commands (Windows PowerShell, from the repository root)

Unit tests (no GPU, no dataset access):

```powershell
& $Python -B -W ignore -m unittest `
  research_integration.preprocessing_table1.test_protocol `
  research_integration.preprocessing_table1.test_runtime_io `
  research_integration.preprocessing_table1.test_aggregate -v
```

Static preflight only (no model, no CUDA context, no benchmark image decode):

```powershell
.\run_doco_table1.ps1 -Arm Both -PreflightOnly
```

Full run (GPU required; sequential streams in frozen order; safe to re-run):

```powershell
.\run_doco_table1.ps1 -Arm A0            # first arm
.\run_doco_table1.ps1 -Arm P1            # second arm
.\run_doco_table1.ps1 -Arm Both -Resume  # resume/continue both arms
```

Restrict streams or change roots:

```powershell
.\run_doco_table1.ps1 -Arm A0 -OodDatasets places365 textures `
  -OutputRoot D:\DOCO_PREPROCESSING\FULL_TABLE1 -DataRoot D:\datasets\DOCO
```

Aggregate validated artifacts into paper-format exports (runs tests first):

```powershell
.\aggregate_doco_table1.ps1
.\aggregate_doco_table1.ps1 -SkipTests   # exports only
```

## Output layout

```
D:\DOCO_PREPROCESSING\FULL_TABLE1\
  preflight\{A0,P1}_preflight.json        # static preflight reports
  {A0,P1}\RUNNER_SUMMARY.json
  {A0,P1}\{stream}\INITIAL_STATE.json     # initial model/prompt/RNG state (hash-bound)
  {A0,P1}\{stream}\domains\{idx}_{corruption}\
      metrics.json                        # ACC/AUC/H + entropy AUC + counts + path-order hash
      samples.npz                         # logits/labels/preds/routing/score_ent/paths
      state\state.pt                      # boundary model/optimizer/RNG checkpoint (resume point)
      COMPLETE.json                       # written last; hashes everything above
  {A0,P1}\{stream}\STREAM_COMPLETE.json   # all 15 domains validated in frozen order
  TABLE1_RESULTS.csv | .md | .xlsx        # exact 4-row x 16-column table
  PER_CORRUPTION.csv                      # 180 rows (2 arms x 6 streams x 15), full precision
  PAIRED_DELTAS.csv                       # 90 domain + 6 stream + 1 overall paired deltas
  DOMAIN_CURVES.png                       # per-stream ACC/AUC curves, A0 vs P1
  PROTOCOL_AUDIT.md                       # preflight status, reuse decision, hashes, H diagnostics
  AGGREGATION_SUMMARY.json
```

## Protocol summary

- Severity 5, kappa 0.5, seed 1, batch 64, `drop_last=True`, ViT-B/16, source 300 samples.
- 15 corruptions x 6 streams (`places365 textures inaturalist sun ssb_hard ninco`).
- Per domain: nominal 5000 ID + 5000 OOD, evaluated 4992 + 4992 = 9984 samples, 156 batches.
  The evaluated split comes from the real `DataLoader(shuffle=True, generator=seed 1)` order,
  including the `base_seed` draw the iterator performs before `randperm`; `preflight.py`
  reproduces that order exactly (unit-tested against a real `DataLoader`).
- Main AUC: native entropy score with `roc_auc_score(ID=1, OOD=0)`. MLS/Energy/MSP are
  auxiliary only.
- Domain H = `2*ACC*AUC/(ACC+AUC)`; stream H = mean of 15; Overall H = mean of all 90;
  Avg ACC/AUC = mean of six stream means. Published H = 70.1 is a reference constant.

## Known facts and blockers

- **Existing A0 reuse is refused (rerun A0).** `D:\DOCO_HCP\intervention_full_A0\A0_native`
  matches the canonical sample order but does not bind the checkpoint SHA256, does not
  declare native entropy AUC, and records no initial source/prompt state. The strict gate
  therefore reports `comparability: rerun A0`; pass `-ReuseExistingA0` only if those
  artifacts are upgraded to the same evidence standard.
- **Published H diagnostic.** Mean of per-stream harmonics computed from the rounded
  published stream cells is 70.302 (+0.202 vs published 70.1); harmonic mean of rounded
  published Avg ACC/AUC is 70.542 (+0.442). Rounded cells cannot recover the true mean of
  90 unrounded domain H values, so neither diagnostic replaces the published constant.
- **No GPU benchmark has been executed by this harness.** Only static preflight (both arms
  PASS) and unit tests were run. Measured cells remain `NA/INCOMPLETE` until a full run
  completes; the aggregator never fabricates values and reports `paper_parity_claimed:
  false` until all six streams are complete in both arms.
