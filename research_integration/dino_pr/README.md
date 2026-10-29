# D0 DINOv2-DOCO — implementation and readiness

**Current status: D0 artifact/preflight/smoke PASS; K-2 PASS; D1 continual pilot COMPLETE (12/12, K-5 FAIL); D2 NOT started.**

See [ARTIFACT_PREPARATION.md](ARTIFACT_PREPARATION.md) for current blocker status,
verified paths/digests, mapping evidence, deterministic sample selection and the
ready-to-use deferred smoke command. The local `.local.json` manifests now exist.
Current verification: **47 unit tests pass** in both interpreters (24 artifact/D0 tests + 23 D1 pilot tests), strict pretrained CPU loading passes,
20,192 input images decode/preprocess, all 192 smoke rows match native metadata.
S3 completion, actual source entropy acceptance, GPU feasibility and model accuracy
are not inferred from artifact preparation.

Full replacement of the native predictor, not a sidecar: official non-register
DINOv2-B/14 + released ImageNet-1k **one-layer** head, both frozen. Only eight
visual prompt tokens train. No classifier fitting, class expansion or extra
source labels for a probe.

All new files live here. No changes to `imagenet/`, baseline environments,
datasets, audit reports, or S1–S3 processes/artifacts. Checkpoints were downloaded
only in the subsequent user-authorized artifact-preparation stage; no GPU was
queried/used. The existing unrelated
AnaNC Python environment was used read-only for CPU tests; nothing installed.

## What is implemented

| File | Function |
|---|---|
| `adapter.py` | Official token pipeline, shallow visual prompts, real-patch pooling, DOCO-compatible feature/head facade |
| `loading.py` | Strict loading from local hashed weights + clean pinned official source checkout; imports and constructs original DOCO without editing it |
| `preprocessing.py` | RGB, CenterCrop(224), ToTensor, explicit ImageNet normalization; no resize to 256/518 |
| `artifacts.py` | File SHA256 checks, checkout revision check, strict 1,000-synset head/native order comparison |
| `source.py` | New raw 1,536-D source mean/std; native entropy filter and sample-std convention; records accepted IDs |
| `diagnostics.py` | Raw logits versus independent official dictionary-output path; non-mutating finite-difference/gradient prompt response |
| `preflight.py` | Default standard-library verification; optional strict CPU loading, image checks and native metadata parity; never CUDA |
| `prepare_artifacts.py` | Reproducible local weight/mapping/sample manifests; no predictions, CUDA, downloads or overwrites |
| `native_metadata.py` | Read-only path/index reference in native interpreter, without images/models/GPU |
| `smoke.py` | Deferred **three batches of 64**, native bootstrap/refinement, exact repeat, frozen-state/source-stat checks, gradient and VRAM telemetry |
| `d1_arms.py` | D1 arm registry, per-arm target/source transforms, pinned source statistics, FRZ source-only forward, prompt telemetry |
| `d1_runner.py` | Single (arm, stream) D1 job: D0/S3 gates, run dir + resume policy, domain loop, integrity checks, `stream_complete.json` |
| `d1_metrics.py` | Domain metrics (4 output AUROC scores, H, routing), macro aggregation (domain→stream→benchmark), paired deltas, K-5 gate |
| `launch_d1.ps1` | Sequential 12-job supervisor: correct interpreter per arm, per-job logs, skip-if-complete |
| `tests/` | CPU-only contract, preprocessing, mapping, loader, native routing, source-stat, smoke-guard and D1 pilot tests |

### Head/features/prompt contract

For each image, `h = concat(normalized_CLS, mean(normalized_real_patch_tokens))`.

- `forward_raw_features(x)` -> `[B, 1, 1536]`, no prompts inserted.
- `forward_features(x)` -> `[B, 1, 1536]`, eight prompts inserted **after** official
  positional embedding, before transformer blocks.
- `.vit.head` -> frozen `Linear(1536, 1000)` with released weight **and bias**.
- `.vit.forward_head(features)` -> `[B, 1000]`.
- `.forward_source_only(x)` -> unprompted frozen classifier control.
- `.forward(x)` -> prompted logits.

The singleton feature is a classifier-input vector, not a renamed 768-D CLS.
The patch mean excludes CLS, all eight prompt tokens, and would need separate
register handling if registers were ever supported. This implementation rejects
register checkpoints, four-layer heads, other widths and other resolutions.
Inserting zero-valued prompts is **not** equivalent to omitting prompt tokens:
the extra tokens still alter attention normalization.

`build_native_doco()` uses the **original** `method.doco.DOCO`:

- cosine against `.vit.head.weight` rows; `(1 - max_cos) * 100`;
- KMeans K=2, `random_state=0`, `n_init=10`, FIFO 512;
- beta 0.5, LR 0.1, alpha 0.999, warmup 50, refine 1;
- native optimizer rebuild, prompt-state loading, ID/OOD branch timing and reset.

The adapter is passed directly, rather than through native `configure_model`,
which would wrap it again as a timm `PromptViT`. Source moments are supplied
explicitly rather than calling native `obtain_src_stat`, whose transform and
feature API are tied to timm. No algorithm method is replaced; smoke attaches
observation-only instance wrappers for gradient/count telemetry.

Native DOCO hardcodes `.cuda()` in its adaptation path. CPU tests exercise its
actual cosine, KMeans, FIFO, configuration and reset, but **do not** pretend to
validate native full adaptation on CPU. The gradient unit test checks the native
mean/std-plus-pairwise-cosine objective through the adapter. Full native
adaptation is reserved for the unexecuted GPU smoke.

## Initial implementation verification (historical)

Command, from the repository root (PowerShell):

```powershell
$env:CUDA_VISIBLE_DEVICES = ''
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
& "C:\Users\s2\cl try\ANANC\AnaNC\scripts\python.exe" -B -m unittest discover -s "research_integration/dino_pr/tests" -t "." -v
```

Result: **19 tests passed**, 1.767 seconds reported by unittest. Runtime:
Python 3.10.11, torch 2.6.0+cu126, torchvision 0.21.0+cu126, timm 1.0.15,
scikit-learn 1.4.2. CUDA was hidden, CPU threading limited to one. A native
`timm.models.helpers` deprecation warning does not affect the result.

The fixture backbone has genuine B/14 tensor dimensions but cheap token-mixing
blocks and random weights. It is **not** pretrained DINOv2 and provides no
evidence of accuracy, pretrained prompt leverage, or VRAM feasibility.

Tests check:

- exact raw feature/logit agreement with an independent official-style dict path;
- head shape rejection, raw/prompted separation, poisoned-prompt pooling exclusion;
- finite nonzero prompt gradients, optimizer changes only prompt values, frozen
  backbone/head unchanged;
- exact crop geometry, ImageNet normalization, grayscale-to-RGB conversion;
- native 1,000-synset map, swapped/duplicate/missing order rejection, checksum,
  provenance and source commit guards;
- strict local-only construction (`source='local'`, `pretrained=False`), with
  mocked artifact/source boundaries, not downloaded weights;
- native cosine/KMeans/FIFO/reset, source entropy selection and insufficient-data
  failure without changing the threshold;
- diagnostic parameter/RNG non-mutation and guards that stop before CUDA if S3
  completion is not explicitly acknowledged.

Test temporary files use `C:\Users\s2\AppData\Local\Temp\opencode`; bytecode
generation is disabled, including while importing baseline modules.

## Initial required artifacts (historical checklist; now prepared)

The list below describes the original implementation stop point. Items 1–5 and
the optional native-reference manifest are now prepared and CPU-verified; use
[ARTIFACT_PREPARATION.md](ARTIFACT_PREPARATION.md) for current status. Item 6 remains
an explicit scheduling gate. Old wording about absent artifacts is historical.

1. **Official DINOv2 source checkout**, clean, pinned to an actual 40-character
   commit; not present/provided for this implementation. The loader builds from
   this checkout only, and rejects an imported backbone from another location.
2. **Backbone and released one-layer head**, with local paths and trusted SHA256
   values. No downloads occurred; template hashes are intentionally `null`.
   The code never falls back to random weights, a probe, DINO v1, or remote hub.
3. **Head output order evidence:** 1,000 ordered synsets, or synset-to-index JSON,
   accompanied by provenance tied to the released head. Compare every index
   with `imagenet/robustbench/data/imagenet_class_to_id_map.json`. A matching
   shape or simply copying the native map does **not** prove the head's semantic
   class order. There is no automatic output permutation. Labeled sanity images
   and matched-protocol clean evaluation remain future validation.
4. **Pinned source-candidate manifest:** clean ImageNet-train images, in a fixed
   candidate order, enough to accept 300 examples after the native entropy
   filter. A candidate list of just 300 is generally insufficient. Different
   backbones may accept different identities even from the same candidate list.
5. **Exactly 192 smoke images** in the intended stream-start batch order, with
   unique IDs, disjoint from the source candidates. No images were discovered,
   selected, decoded from datasets or cached in this implementation session.
6. **S3 completion** before any GPU execution. This code does not inspect,
   resume, edit or monitor the other session. `--after-s3` is an explicit
   acknowledgement, not automatic proof of completion.

Templates are `weights_manifest.template.json`,
`native_reference_manifest.template.json`, `source_candidates.template.json`,
and `smoke_batches.template.json`. Create separate `.local.json` manifests after
artifacts are available; do not fill in guessed digests or invented source pins.
Relative paths resolve against the manifest directory. Origin URLs are metadata,
not download instructions executed by the program.

Image manifest row format:

```json
{
  "samples": [
    {"sample_id": "unique-base-image-id", "path": "absolute-or-relative-local-image", "label": 0}
  ]
}
```

Source labels must be 0..999; smoke OOD labels are -1. These labels are checked
as metadata and never passed to DOCO or used for source selection. Image files
are opened read-only only when the deferred smoke is run. The smoke runner uses
sequential manifests, workers=0, isolated DataLoader generators, and does not
construct the native benchmark loader: it is an integration smoke, not an S3
equivalence run or a continual efficacy evaluation.

### Initial template preflight result (historical)

```powershell
python -B -m research_integration.dino_pr.preflight --manifest "research_integration/dino_pr/weights_manifest.template.json"
```

Observed exit code **2**, expected:

```json
{"status": "BLOCKED", "reason": "Local artifact path and trusted lowercase SHA256 are required", "gpu_used": false}
```

The initial fixtures did not verify pretrained artifacts or mapping. Subsequent
artifact preparation verified real files, mapping provenance and strict CPU
loading; source entropy acceptance and GPU gates are still deferred.

## Deferred GPU smoke command — NOT EXECUTED

Only after the S3 owner confirms completion and the local artifacts/manifests
above exist, run from the repository root with a compatible **experiment** Python
(the existing environment used for CPU tests is one candidate; do not alter the
baseline environment):

```powershell
$env:CUDA_VISIBLE_DEVICES = '0'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:CUBLAS_WORKSPACE_CONFIG = ':4096:8'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
& "C:\Users\s2\cl try\ANANC\AnaNC\scripts\python.exe" -B -m research_integration.dino_pr.smoke --after-s3 --manifest "research_integration/dino_pr/weights_manifest.local.json" --source-candidates "research_integration/dino_pr/source_candidates.local.json" --smoke-batches "research_integration/dino_pr/smoke_batches.local.json" --native-manifest "research_integration/dino_pr/native_reference_manifest.local.json" --output-dir "research_integration/dino_pr/results/d0_smoke_001"
```

`--native-manifest` is optional if the existing native ViT checkpoint is not
available for G-P; omitting it leaves the paired native prompt-response comparison
**PENDING**, not passed. It must refer to the actual native ImageNet classifier
checkpoint, not cached DINO v1 weights. `.pth` tensor state dict and `.safetensors`
are supported for this optional reference; no pretrained factory download is used.

Expected smoke checks/outputs:

- independent official raw-head parity at 224 (no timm port used);
- finite/nonzero prompt response, trained LayerScale gamma summaries, optional
  ViT/DINO response ratio normalized per feature dimension;
- new raw source `(std, mean)` with native entropy threshold and correction=1;
- three physical batches of 64 using original DOCO, normally one 50-step
  bootstrap and two one-step refinements when each mask admits >1 image;
- finite native logits and prompt gradients, frozen state identical to native
  snapshot, fixed source reference unchanged;
- exact two-run repeat of logits, masks, saved prompt and source stats;
- allocated/reserved GPU peak and per-batch time/admission/pool telemetry;
- reserved-memory gate <=11 GiB **for observed smoke admission counts**, not a
  guarantee for every possible all-ID batch or full stream;
- checksums of selected baseline code/config files before and after;
- `smoke_report.json` and `smoke_tensors.pt` in a **new** directory below this
  package only. Existing output directories and paths outside it are rejected.

The script never runs clean-ImageNet 5k evaluation, any full corruption domain,
S1/S2/S3, a benchmark sweep or the paired continual pilot. Even successful smoke
is labeled `SMOKE_PASSED_D0_STILL_PARTIAL`. Accuracy and continual utility remain
unmeasured. Unexpected native mask/entropy behavior is reported as a failed
smoke; thresholds, KMeans and update policy are not repaired silently.

## D1 continual pilot (complete)

6 arms × 2 streams (`imagenet_c_places365` 15 domains, `laion_c_places365` 6 domains)
= 12 jobs, 126 domains, run sequentially from the repository root:

```powershell
# supervisor (all 12; skips completed jobs)
powershell -NoProfile -ExecutionPolicy Bypass -File "research_integration\dino_pr\launch_d1.ps1"
# analysis only (offline, no GPU)
& "C:\Users\s2\cl try\DOCO\reproduction_setup\.runtime\mamba\envs\doco\python.exe" -B -X utf8 -m research_integration.dino_pr.d1_metrics --run-root "D:\DOCO_D1_PILOT" --out-dir "research_integration/dino_pr/results/d1_pilot_001"
```

Raw run root `D:\DOCO_D1_PILOT` (per-domain npz/metrics/state, `stream_complete.json`,
`_logs/`); development smokes used a separate root `D:\DOCO_D1_SMOKE`. Analysis output
(`per_domain.csv`, `paired_deltas.csv`, `summary_metrics.json`, `k5_gate.json`) is in
`results/d1_pilot_001/`. All 12 runs verified `complete` with `problems=[]`,
baseline checksums unchanged, bootstrap exactly 1 (adapted) / 0 (FRZ).

Verdict: **K-5 FAIL** — routing leg PASS (+6.69 pp AUROC_route, D-NRM vs V-NAT),
ACC leg FAIL (−5.20 pp, required ≥ −1 pp). Full tables, paired deltas, trajectories,
runtime/VRAM/telemetry and caveats: [../reports/d1_pilot_report.md](../reports/d1_pilot_report.md).

## Clarifications to the feasibility report

Implementation deliberately preserves the following technical distinctions:

- LayerScale's **initialization** (`1e-5` in one timm factory) says nothing about
  trained checkpoint gamma magnitudes. The official hub factory uses its own
  defaults and the pretrained state overwrites gamma. Measure actual gamma and
  prompt response; a response ratio below 0.1 is diagnostic, not proof that
  adaptation is inert or a reason to rescale gamma/LR in the primary arm.
- `train_info` is a fixed source reference; native `forward_and_adapt` computes
  target batch moments against it. Adaptation must **not** overwrite the source
  mean/std. The smoke explicitly checks this.
- Published clean ACC is not a wiring oracle at a different head/resolution/
  transform/subset. This implementation checks exact raw logit construction;
  clean accuracy needs a matched evaluation protocol before applying a numerical
  gate against published results.
- A head-input dimension change does not imply a known sqrt(2) loss/gradient
  scale. The patch mean and CLS can have different statistics. Keep beta/LR
  native and measure losses rather than silently normalizing them.
- 518px feasibility and a 5–6 GiB estimate are not measured results. No hardware
  feasibility conclusion is made in this CPU-only implementation.
- Source candidate order is pinned, not the accepted identities across models.
  Source preprocessing here fixes 224 crop geometry and DINO normalization,
  explicitly avoiding timm's 518 default. The normalized DINO arm is a declared
  preprocessing difference from the untouched native target pipeline.

**Current stop point:** D0 (artifacts, preflight, GPU smoke) and K-2 passed; D1 continual
pilot complete (12/12, analysis in `results/d1_pilot_001/`, report in
`../reports/d1_pilot_report.md`, K-5 FAIL). D2 (full 12-stream matrix) has not run.
