# DOCO OCTTA Protocol Equivalence Audit (READ-ONLY)

**Scope:** Does the 126-condition native routing audit
(`research_integration/native_kmeans_failure_audit/`, artifacts in `D:\DOCO_ROUTING_AUDIT`)
preserve the actual native DOCO OCTTA continual domain-switching protocol?

**Mode:** Read-only scientific audit. No benchmark was run, no dataset or baseline was
modified, no artifact was moved/deleted/repaired. The only file created is this report.
Evidence classes used throughout: **(A)** code control flow, **(B)** runtime evidence
(persisted logs/artifacts), **(C)** genuinely missing evidence.

**Sources inspected:** `imagenet/octta_main.py`, `imagenet/octta_methods.py`,
`imagenet/method/doco.py`, `imagenet/method/vpt.py`, `imagenet/octta_data.py`,
`imagenet/octta_metrics.py`, `imagenet/conf.py`, `imagenet/cfgs/ood_doco.yaml`,
launchers (`imgnetcXratio_octta.sh`, `laioncXseverity_octta.sh`, `run_doco_benchmarks.ps1`),
audit runner (`run_audit.py`, `audit_config.py`, `run_remaining.ps1`), instrumentation
(`research_integration/code/run_doco_instrumented.py`, `run_doco_plain.py`,
`check_equivalence.py`, `reports/instrumentation_equivalence.md`),
artifacts in `D:\DOCO_ROUTING_AUDIT\{runs,cache,progress}`, `audit_integrity.json`,
`coverage_matrix.csv`, official native runs under
`reports/phase2_doco_reproduction/` and `reproduction/phase2/runs/`.
Git: `imagenet/octta_main.py` and `imagenet/method/doco.py` are unmodified since
commit `c2f4c8b` ("Initial release"); working tree has no tracked modifications to
`imagenet/` (only untracked additions such as `research_integration/`).

---

## 0. Overall verdict

**B. PARTIALLY EQUIVALENT.**

The audit reproduces the native DOCO *algorithm code*, hyperparameters, seed, sampling
construction, and per-condition data splits, and its instrumentation is proven passive.
It does **not** reproduce the native *state lifecycle across corruption domains*: the
native benchmark is a set of **independently reset OOD-condition streams, each switching
through all corruptions continually (15 for ImageNet-C, 6 for LAION-C) with no reset
between corruptions**, whereas the audit executes **126 independent single-corruption
cold-start conditions**. 12 of 126 conditions (the first corruption of each native
stream order: `gaussian_noise` ×6 for ImageNet-C, `mosaic` ×6 for LAION-C) are
position-aligned with a native stream start; the other 114 correspond to native states
that never exist in the official benchmark.

### Direct answers

1. **Are the 126 routing audit results valid for the original OCTTA continual switching
   benchmark?** Not as a whole. Only the 12 first-position conditions are position-
   equivalent to native stream starts (and even those carry one residual, testable gap:
   full-scale loader-order equality, item 11). The other 114 conditions were produced
   under state (empty KMeans pool, no adapted prompt, fresh 50-step bootstrap) that the
   native stream does not have at those domain positions — their routing decisions are
   *not* the decisions the official benchmark makes at those domains.
2. **Which results remain valid as independent-domain diagnostics?** All 126 remain
   internally valid as **cold-start single-domain routing diagnostics** (native DOCO
   code path, passive hooks verified by Gate C, seed=1 verified, hashes intact,
   9984 samples/condition verified). The 12 first-position conditions additionally
   support "native stream-start" claims once the smoke test in item 5 passes.
3. **Re-execution scope?** For continual-switching claims: re-execute **12 OOD streams**
   (6 ImageNet-C + 6 LAION-C, each with its full `CORRUPTION.TYPE` list and native reset
   semantics) with routing capture — that re-covers all 126 domain positions under
   authentic state boundaries; re-running the 126 conditions as currently shaped would
   not fix anything. If the study is reframed as cold-start diagnostics: **none**.
   Nothing is re-run now (stopped at verdict per instructions).
4. **Offline score-vs-boundary comparison?** Safe **only** under the cold-start framing
   on the existing caches (scores, `id_mask`, logits, paths per condition are internally
   consistent and captured by native code). Unsafe for any claim about native
   continual-boundary behavior (pool mixing, prompt-carried routing, boundary
   instability) until stream data exists — the audit as executed contains **no
   cross-domain pool or prompt state at all**, so those analyses are structurally
   unobservable in it (see §5, D3).
5. **Smallest controlled smoke test:** two steps, ~15 min GPU total (§6, "Minimal smoke
   test"). S1: one full-scale single-domain run through the *plain* harness (original
   loader, `num_workers=4`) vs the existing `imagenet_c_gaussian_noise_places365_sev5`
   cache — exact-match test of ordering/instrumentation at production scale.
   S2: a 2-domain stream (`gaussian_noise`→`shot_noise`) under native control flow —
   observe carried pool/prompt at domain-1 entry and quantify divergence from the
   cold-start `shot_noise` cache.

---

## 1. Phase 1 — Original protocol (reconstructed from code + official runs)

### 1.1 Model construction and reset scope

- Model is built **once per process**: `octta_main.py:46-53` (`load_model` +
  `build_adaptation_model`), inside `evaluate()` before any loop.
- Reset helper: `octta_main.py:29-41` — `reset_model_if_needed(model, corruption_index)`
  calls `model.reset()` **only when `corruption_index == 0`**; for every other index it
  logs `"not resetting model"` and returns (`:30-32`). Call site: `octta_main.py:69`.
- Reset semantics in DOCO: `method/doco.py:327-335` — reload model/optimizer state
  snapshot taken at construction (`doco.py:44-46`), `adapted_prompt_stats = None`,
  `ood_scores_pool.clear()`.
- Therefore with `CORRUPTION.SEVERITY: [5]` (`cfgs/ood_doco.yaml:9-10`) the reset fires
  once at the very start (a no-op on a freshly built model) and the model is **never
  reset between corruptions**. (For multi-severity configs it would also reset at the
  first corruption of each severity block; not used officially.)
- **(B)** Official run
  `reports/phase2_doco_reproduction/table1/ratio_50/doco/places365/official_output/doco_261016_225543_ICPL_ID5k-OOD5k_L8.txt`:
  15 × `"Starting evaluation for <corruption> with severity 5"`, `resetting model`
  at line 75 (once), `not resetting model` at lines 85–215 (14×), `RNG_SEED: 1`.
  Official command (`.../places365/command.txt`): `octta_main.py --cfg ood_doco.yaml
  RNG_SEED 1 CORRUPTION.NUM_EX 5000 CORRUPTION.NUM_OOD_SAMPLES 5000 TEST.BATCH_SIZE 64
  OPTIM.DOCO_BETA 0.5 OPTIM.DOCO_PROMPT_NUM 8`, repo commit `4b602be` (current HEAD).

### 1.2 OOD dataset loop boundaries

- There is **no OOD loop inside `octta_main.py`**. The OOD dataset is one config value
  (`CORRUPTION.OOD_DATASET`, `conf.py:64`, `ood_doco.yaml:6`).
- The OOD loop lives in the launchers and creates **one separate OS process per OOD
  condition**:
  - `imgnetcXratio_octta.sh:95-119` — `for dataset in "${OOD_DATASETS[@]}"` → each
    iteration launches a fresh `python octta_main.py …` (`:105-116`).
  - `laioncXseverity_octta.sh:106-153` — same structure (`:137-149`).
  - `run_doco_benchmarks.ps1:62-92` (`Run-One` spawns a new Python subprocess per
    condition; `:75` sets `RNG_SEED 1`).
- Consequence: **state (prompt, pool, RNG, source stats) never crosses an OOD boundary**
  in the native benchmark — each OOD condition is an independent stream.

### 1.3 Corruption/domain loop boundaries

- `octta_main.py:60-61`: `for severity in cfg.CORRUPTION.SEVERITY:` (outer) →
  `for i_x, corruption_type in enumerate(cfg.CORRUPTION.TYPE):` (inner).
- ImageNet-C `TYPE` = all 15 corruptions in order (`ood_doco.yaml:11-26`) evaluated
  **in one process, in order, without reset between them** (verified in official log,
  §1.1).
- LAION-C `TYPE` = 6 corruptions in order `mosaic, vertical_lines, glitched, luminance,
  geometric_shapes, sticker` (`laioncXseverity_octta.sh:66-74`;
  `run_doco_benchmarks.ps1:51`). Runtime evidence (partial): pilot log
  `reproduction/phase2/runs/T11_doco_inaturalist/doco_261016_213738_LCIN_ID5k-OOD5k_L8.txt`
  shows 1 reset + `not resetting model` markers across ≥4 consecutive LAION corruptions
  (log ends after `luminance`; appears truncated — 6-domain continuation is A-evidence
  from the launcher/`TYPE` list, B-evidence for ≥4 domains).
- **Structure answer:** the original benchmark = *independently reset OOD-condition
  streams with continual corruption switching inside each stream.* Both halves matter;
  the audit preserved the first half only.

### 1.4 Prompt initialization and cross-domain propagation

- Init: `method/vpt.py:23-30` — `nn.Parameter(torch.zeros(...))` then
  `nn.init.uniform_(...)` (consumes global torch RNG at a fixed point in the build
  sequence). Trainable-only-prompt setup: `doco.py:354-362` (`configure_model`).
- `adapted_prompt_stats` starts `None` (`doco.py:48`); set once at bootstrap
  (`doco.py:198-202`); EMA-updated every refinement step (`doco.py:65-73`,
  `alpha = DOCO_EMA_ALPHA = 0.999`, `ood_doco.yaml:38`).
- Propagation: because `reset()` is only called at `i_x == 0` (`octta_main.py:69`),
  `adapted_prompt_stats`, the live prompt tensor, and the optimizer state **carry
  across every corruption boundary** in the official stream. Routing itself consumes
  the propagated prompt: `doco.py:79-84` — once an adapted prompt exists, routing
  features are computed from the *prompted* forward (`_load_saved_prompt_into_model`,
  `doco.py:59-60`), otherwise from raw features.
- Cleared only in `reset()` (`doco.py:334`) — which per §1.1 happens once per process.

### 1.5 KMeans score history: init, update, reset

- Init: `doco.py:51` — `deque(maxlen=gmm_pool_size=512)` (`ood_doco.yaml:39`),
  empty at construction.
- Update: `doco.py:94-106` — every batch extends the pool (`:96`), fits
  `KMeans(n_clusters=2, random_state=0, n_init=10)` on the **whole pool** (`:98-99`),
  predicts the current batch, flips labels so cluster 0 = low score (`:102-103`).
- Reset: `doco.py:335` (`ood_scores_pool.clear()`) — only via `reset()`, i.e. only at
  `i_x == 0`. **The pool therefore carries the last ≤512 scores of the previous
  corruption(s) across every domain boundary of the official stream.** Note the pool
  is empty only for the first 8 batches of a stream (64 samples/batch × 8 = 512).

### 1.6 Bootstrap 50-step: location and frequency

- Trigger: `doco.py:248-260` — in `forward()`, if `x_id.shape[0] >
  min_samples_for_adapt (=1)` (`doco.py:36`) and `adapted_prompt_stats is None`
  (`doco.py:253`), `_bootstrap_new_prompt` runs `warmup_step` optimization steps on
  that one batch (`doco.py:170-203`, loop at `:187`), then stores the stats (`:198-202`).
- Step count: `warmup_step` default 50 (`doco.py:23`) is overridden with
  `cfg.OPTIM.STEPS` at `octta_methods.py:151`; `OPTIM.STEPS: 50` in `ood_doco.yaml:33`.
- Bootstrap starts from the construction snapshot (`doco.py:172-177`) and rebuilds a
  fresh AdamW over prompts (`doco.py:179`).
- **Location:** first qualifying batch of the stream (i.e., batch 0 of
  `gaussian_noise`/`mosaic`). **Frequency:** exactly once per native stream (once
  `adapted_prompt_stats` is set it never becomes `None` again until `reset()`); with
  the official launchers that is **1 bootstrap per OOD-condition process**
  (≈12 processes for the canonical parameterization), *not* per corruption.

### 1.7 Subsequent one-step refinement

- `doco.py:31` (`refine_step = 1`); `_refine_existing_prompt` (`doco.py:139-168`)
  re-loads the saved (EMA) prompt (`:141`), rebuilds AdamW (`:143`), runs 1 step
  (`:153`), then EMA-updates stats (`:164-167`).
- In the native stream this path runs for **all batches of `gaussian_noise` after batch 0
  and for all batches of corruptions 2..15** — always from carried state.

### 1.8 Source statistics initialization/caching

- `octta_methods.py:158-160` (`setup_doco`): `doco_model.obtain_src_stat(data_path,
  num_samples=cfg.SRC_NUM_SAMPLES)` — once per model construction (i.e., once per
  process/stream). `SRC_NUM_SAMPLES = 300` (`conf.py:177`).
- `doco.py:283-323`: ImageNet-train loader with `shuffle=True` and **no generator**
  (global RNG, `doco.py:294-298`), entropy-filtered features, `self.train_info =
  torch.std_mean(features)` (`:321`). Consumed by losses at `doco.py:128-137, 386-387`.
- RNG timeline in native: seed applied in `load_cfg_from_args`
  (`conf.py:371-382`) → `load_model` (weight-init RNG) → `configure_model` (prompt
  uniform init, `vpt.py:26-30`) → `obtain_src_stat`. `train_info` is shared by all 15
  domains of the stream.

### 1.9 Inference mask vs update mask

- One mask, computed once per batch, used for **both**: `_split_batch`
  (`doco.py:108-124`) → `id_mask` from KMeans (`:113`), splits `x_id`/`x_ood`.
- Update: only `x_id` feeds bootstrap/refine (`doco.py:248-260`); OOD samples are
  inference-only (`_infer_ood`, `doco.py:213-219`).
- Inference: ID outputs are produced *during* the adaptation forward (pre-step outputs,
  `doco.py:154-162/188-196`); OOD inference runs *after* the ID adaptation in the same
  batch (`doco.py:264`), so it sees the just-updated prompt; outputs are merged by the
  same mask (`doco.py:266-270`).
- Metrics layer (`octta_metrics.py:134-160`) consumes `model(imgs)` under
  `model.eval()` + `torch.no_grad()` (`:138, :143`); DOCO's adaptation still runs via
  `@torch.enable_grad()` on `forward_and_adapt` (`doco.py:380`).

### 1.10 Effective RNG seed and data ordering

- Default seed `1010` (`conf.py:130`) is **overridden to 1** by every official launcher:
  `imgnetcXratio_octta.sh:108`, `laioncXseverity_octta.sh:140`,
  `run_doco_benchmarks.ps1:75`; confirmed in official log (`RNG_SEED: 1`) and
  `command.txt`. Seeding + determinism: `conf.py:371-382`; CUBLAS env set before torch
  import (`octta_main.py:4`).
- ID selection: first `NUM_EX` indices (`octta_data.py:169`).
- OOD selection: `np.random.RandomState(cfg.RNG_SEED)` shuffle, take first
  `NUM_OOD_SAMPLES` (`octta_data.py:139-154`) — deterministic per corruption path.
- Concat order ID‖OOD (`octta_data.py:219-220`); loader: fresh
  `torch.Generator().manual_seed(RNG_SEED)` **per corruption** (`octta_data.py:313-315`),
  `shuffle=True, num_workers=4, drop_last=True, worker_init_fn=seed_worker`
  (`:317-325`) → 9984 samples/batch-count 156 at 5000+5000. Because the generator is
  local and re-seeded identically for every loader, **each domain of the stream draws
  the same permutation over its own dataset** (A).
- Official reproduction used ratio 50 → 5000/5000 (`run_doco_benchmarks.ps1:100-108`),
  batch 64, beta 0.5, prompt 8 — matching the audit's parameterization.

---

## 2. Phase 2 — Audit runner vs native: side-by-side

| # | Protocol element | Native (OCTTA) | Audit runner | Verdict |
|---|---|---|---|---|
| 1 | Model construction scope | Once per process/stream (`octta_main.py:46-53`) | Fresh `load_model`+`build_adaptation_model` **per condition** (`run_audit.py:107-121`); `build_s≈8.2 s` in **all 126** `*_state.json` (B) | **FAIL** (scope) |
| 2 | Reset/carry boundary | `reset()` only at `i_x==0` (`octta_main.py:29-41,69`); carry across 14 (IN-C) / 5 (LAION-C) boundaries; official log: 1 reset + 14 `not resetting` (B) | No `reset_model_if_needed` anywhere in the audit path; each condition is a cold start by construction (`run_audit.py:76-121`; audit logs contain **zero** reset markers) | **FAIL** |
| 3 | OOD-condition independence | Separate process per OOD dataset (launchers §1.2) | Separate model+seed per condition (`run_audit.py:76-104`) → independence preserved | **PASS** |
| 4 | Corruption/domain loop | 15/6 domains per stream, no reset between (`octta_main.py:60-61`, `ood_doco.yaml:11-26`) | `CORRUPTION.TYPE = ['<one corruption>']` per condition (`run_audit.py:83`; config dumps in `D:\DOCO_ROUTING_AUDIT\runs\*.txt` show `TYPE: ['gaussian_noise']` etc.) — **1 domain per condition** | **FAIL** |
| 5 | Prompt init | Same code (`vpt.py:23-30`, `doco.py:354-362`) | Same code (identical build path) | **PASS** |
| 6 | Prompt cross-domain propagation | EMA stats + live prompt carried across all boundaries (`doco.py:65-73,198-202`; no reset between) | `adapted_prompt_stats` re-initialized to `None` for **every** of the 126 conditions (fresh `DOCO.__init__`, `doco.py:48`) — propagation never crosses a recorded condition | **FAIL** |
| 7 | KMeans history init/update | Empty deque at stream start; fills during domain 0 (`doco.py:51,96`) | Same code (`run_audit.py` uses unmodified `doco.py`); per-condition end-state `ood_pool_len=512` in **all 126** states (B) | **PASS** (mechanics) |
| 8 | KMeans history lifetime across domains | Carries last ≤512 scores across every corruption boundary (`doco.py:51,335` + §1.3) | Pool cleared by construction at the start of **every** condition; only *within*-condition history exists | **FAIL** (lifetime) |
| 9 | Bootstrap 50 steps | Once per stream, at batch 0 of domain 0 (`doco.py:170-203,248-260`; `octta_methods.py:151`; `ood_doco.yaml:33`) | Once per condition → **126 bootstraps vs ≈12 native**; adapted stats present at end of all 126 states (B) | **FAIL** (frequency/location for 114 conditions) |
| 10 | One-step refinement | Path for all batches after domain-0 batch 0, incl. all carried-state batches (`doco.py:31,139-168`) | Same code, but only reached *within* each condition after its own bootstrap; native's carried-state refinement is never exercised | **FAIL** (for native stream positions ≥1) |
| 11 | Source statistics | Once per stream, shared by 15/6 domains (`octta_methods.py:160`; `doco.py:283-323`) | Recomputed per condition from identical seed timeline (same call order: seed → `load_model` → `configure_model` → `obtain_src_stat`) — values not persisted, so equality is code-inferred | **PASS** (A) / value equality **NOT VERIFIED** (C) |
| 12 | Inference mask vs update mask | One `id_mask` for both (`doco.py:108-124,236-281`) | Identical — same `DOCO.forward`; mask recorded to cache (`run_audit.py:156-157,192`) | **PASS** |
| 13 | Effective seed | 1 (launchers; official log `RNG_SEED: 1`) | 1 (`audit_config.py:72`, `run_audit.py:93`); **all 126** state files report `"seed": 1` (B) | **PASS** |
| 14 | Sample selection (ID/OOD subsets) | First 5000 ID; `RandomState(1)`-shuffle first 5000 OOD (`octta_data.py:139-169`) | Same functions called (`run_doco_instrumented.py:90,104`); 9984 samples/156 batches in all 126 states = native arithmetic | **PASS** |
| 15 | Shuffle order / loader | `generator.manual_seed(1)`, `shuffle=True`, `drop_last=True`, **`num_workers=4`** (`octta_data.py:313-325`) | Same generator/`shuffle`/`drop_last` but **`num_workers=0`** + `_WithPaths` wrapper (`run_doco_instrumented.py:108-118`) | **NOT VERIFIED** at production scale (see below) |
| 16 | Inference/update timing | `model.eval()` + `torch.no_grad()` outer loop, per-batch `model(imgs)` (`octta_metrics.py:138-147`) | Same: `model.eval()` + `torch.no_grad()` + per-batch `model(imgs)` (`run_audit.py:133-164`) | **PASS** |
| 17 | Instrumentation passivity | n/a | Gate C: plain (original loader, `num_workers=4`) vs instrumented, same cfg/seed → predictions exact, logits diff 0.0, state fingerprint identical (`research_integration/reports/instrumentation_equivalence.md`) — but at **NUM_EX=512/NUM_OOD=512, one corruption** | **PASS** (reduced scale) |
| 18 | Artifact integrity | n/a | 126 `*_state.json` + 126 cache.npz + 126 meta.jsonl + 126 prompts.npy; `progress.json` = 126 complete, 2 passes exit 0; spot-check sha256 of `imagenet_c_gaussian_noise_places365_sev5_cache.npz` matches `audit_integrity.json` | **PASS** |
| 19 | Hyperparameters (beta/prompt/lr/steps/batch/EMA/pool) | 0.5 / 8 / 0.1 / 50 / 64 / 0.999 / 512 (`ood_doco.yaml`) | Identical (`audit_config.py:65-73`, `run_audit.py:88-92`; config dumps in run logs) | **PASS** |
| 20 | Severity / ratio coverage | IN-C sev 5, ratio 50 (5000/5000); LAION-C sev 3 (of {1,3}), 5000/5000 | IN-C sev 5 ×90; LAION-C sev 3 ×36 (`audit_config.py:44-60`; all 126 states) | **PASS** |

**Item 15 note (the one mechanical gap inside otherwise-identical segments):** the
permutation is drawn from a locally seeded generator in both loaders, and `num_workers`
does not change *which* permutation is drawn; the only direct runtime proof, Gate C,
was run at 512+512 samples. Equality at the production scale (5000+5000 → `randperm`
over 10000) is strongly supported by code identity but not directly demonstrated →
classified **NOT VERIFIED** pending smoke test S1 (§6).

**Documentation discrepancy (not code):** `run_remaining.ps1:30-39` claims "Satu
continual stream = satu kombinasi (corruption × OOD) … sama seperti protocol
native-nya" (one combination = one continual stream, same as the native protocol).
The native code/launchers contradict this: one native stream = one OOD condition ×
**all** corruptions. `-Mode Validate` (`run_remaining.ps1:1050-1144`) checks git
cleanliness, artifact presence, config fields, batch counts, and sha256 — it does
**not** (and cannot) detect the stream-granularity mismatch documented here.

---

## 3. Phase 3 — State boundary proof

### 3.1 State lifecycle diagram

```
NATIVE (one OS process per OOD dataset; e.g. ImageNet-C, sev 5, OOD=places365, seed 1)

 seed(1) ─ load_model ─ configure_model(prompt init) ─ obtain_src_stat(train_info)   [once]
    │
    ▼  i_x=0  ── reset(): reload snapshot, prompt_stats=None, pool=[]   (no-op: fresh)
 ┌─ domain 0  gaussian_noise ───────────────────────────────────────────────────────┐
 │ batch0: pool 0→64   KMeans(64)   routing=RAW features   bootstrap 50 steps       │
 │ batch1..155: pool→512 KMeans(512) routing=PROMPTED features   refine 1 step      │
 └──────────────────────────────┬───────────────────────────────────────────────────┘
                                │  i_x=1 … no reset ("not resetting model" ×14)
                                ▼
 ┌─ domain 1  shot_noise ───────────────────────────────────────────────────────────┐
 │ ENTER: pool = last ≤512 scores of domain 0 (already 512)                          │
 │        adapted_prompt_stats = EMA(state after domain 0); live prompt adapted      │
 │        → routing uses PROMPTED features from batch0; refine (NO bootstrap)       │
 └──────────────────────────────┬───────────────────────────────────────────────────┘
                                │  … identical for domains 2..14 (no reset)
                                ▼
                          end of stream / end of process  (state dies with process)

AUDIT (one Python process for a whole benchmark pass; 126 conditions; run_audit.py)

 per condition C = (benchmark, corruption, ood):
   reset_cfg() → seed(1) → load_model → configure_model → obtain_src_stat   [every time]
   build new DOCO  (prompt_stats=None, pool=[])                             [every time]
   ┌─ domain 0 of EVERY condition ──────────────────────────────────────────────────┐
   │ batch0: pool 0→64, routing=RAW, bootstrap 50 steps …                            │
   │ batch1..155: pool→512, routing=PROMPTED, refine 1 step                           │
   └────────────────────────────────────────────────────────────────────────────────┘
   state_fingerprint() written to <combo>_state.json (end-of-condition only)
   next condition: brand-new model — nothing carries over (except a re-seeded RNG)

Official native stream positions vs audit coverage:
   native domain positions:  [d0][d1][d2] … [d14]   (state evolves across →)
   audit conditions:        [d0'] [d1'] [d2'] …     (each cold, no arrows)
   position-equivalent:      d0'  only   (gaussian_noise ×6, mosaic ×6 = 12/126)
```

### 3.2 Boundary checks requested (adjacent domains of an official stream)

| Check | Native stream | Audit | Evidence |
|---|---|---|---|
| prompt state leaving domain t → entering t+1 | Persists (no reset between; `doco.py:65-73,334` + `octta_main.py:69`) | **No t→t+1 exists**; every condition re-creates `DOCO` (`run_audit.py:113`) | A: code; B: official `not resetting model` markers; B: `build_s≈8.2 s` for all 126 states |
| KMeans pool leaving/entering | Carries ≤512 scores across boundary (`doco.py:51,335`) | Cleared per condition; all 126 end-states `ood_pool_len=512` (refilled from empty each time) | A + B |
| no unintended reinitialization | Confirmed: `reset()` called only at `i_x==0` (A), official log has exactly 1 reset/14 not-resets (B) | Re-initialization is **intended and unconditional** per condition (A) | A+B |
| correct bootstrap frequency | Once per stream ≈ 12 for the canonical parameterization (A; trigger `doco.py:248-260`) | Once per condition = 126 (A: `doco.py:48` re-null per condition; B: adapted stats present in all 126 end-states) | A+B → **mismatch** |
| correct effective seed | 1 per process (official log/`command.txt`) | 1 per condition (all 126 state files) | B → match |
| matching stream sample selection & ordering | first-5000 ID / `RandomState(1)` first-5000 OOD; per-domain `manual_seed(1)` shuffle (`octta_data.py:139-169,313-325`) | Same selection code + same generator seeding (`run_doco_instrumented.py:90,104,108-118`); counts match (9984/156) | Selection: A+B; Order: A + Gate C at 512 scale (B) → **NOT VERIFIED at 5000/5000** |

### 3.3 Evidence classification (as required)

- **(A) Code control flow:** native continuity across corruptions vs audit rebuild per
  condition — fully established from source (§1, §2).
- **(B) Runtime state:** official native logs prove the continuation markers
  (`resetting model` ×1, `not resetting model` ×14, 15 domain starts, seed 1); audit
  artifacts prove per-condition cold start (fresh build time, single-corruption config
  dumps, empty-start pool implied and 512-end pool, adapted stats at end of each
  condition) and artifact integrity (hash spot-check + progress hashes).
- **(C) Genuinely missing:** (i) native runs never persisted prompt/pool/routing
  fingerprints at domain boundaries — **no numerical continuity trace for the native
  side exists**; (ii) native runs never recorded per-sample `id_mask`/`max_cos`
  (`octta_metrics.py:147-159` only keeps logits/scores) — so **no native routing
  decision set exists to diff against the audit caches**; (iii) `train_info` values are
  not persisted on either side; (iv) start-of-condition state is not written (state is
  captured only at the end, `run_audit.py:170`); (v) full-scale loader-order equality
  not directly demonstrated. **No numerical boundary-continuity proof is claimed or
  fabricated here.**

---

## 4. Phase 4 — Requirement verdicts

| Requirement | Verdict | Basis |
|---|---|---|
| 1. Model construction & reset scope | **FAIL** | Construction per condition ≠ per stream; no native carry semantics (`run_audit.py:107-121` vs `octta_main.py:46-53,69`) |
| 2. OOD dataset loop boundaries | **PASS** | Independent per OOD condition in both (launchers §1.2; fresh model+seed per condition) |
| 3. Corruption/domain loop boundaries | **FAIL** | Native = 15/6-domain continual loop; audit = 1-domain conditions (`run_audit.py:83`) |
| 4. Prompt initialization & cross-domain propagation | **FAIL** | Init identical (PASS); propagation across domains absent (FAIL) |
| 5. KMeans history init/update/reset | **FAIL** | Mechanics identical (PASS sub-item); history lifetime/reset boundary differs (FAIL sub-item) |
| 6. Bootstrap 50-step location & frequency | **FAIL** | 126 vs ≈12; correct only for the 12 first-position conditions |
| 7. Subsequent one-step refinement | **FAIL** | Never exercised on carried state (native's dominant regime) |
| 8. Source-statistics initialization/caching | **PASS** (code/seed) — runtime value equality **NOT VERIFIED** | Same call-order RNG timeline (A); `train_info` not persisted (C) |
| 9. Inference mask vs update mask | **PASS** | Same `DOCO.forward`; Gate C passivity PASS |
| 10. Effective RNG seed | **PASS** | 1 in launchers, official logs, and all 126 state files (B) |
| 11. Data ordering / stream sample selection | Selection **PASS**; shuffle order **NOT VERIFIED** at production scale | A + Gate C at 512/512; `num_workers` 4 vs 0 residual |
| 12. Instrumentation passivity | **PASS** | `instrumentation_equivalence.md` (exact predictions/logits/state) |
| 13. Artifact integrity / coverage | **PASS** | 126/126 states+cache+meta+prompts; hash spot-check OK |

### 4.1 Discrepancies and severity

| ID | Discrepancy | Severity |
|---|---|---|
| D1 | Stream granularity: 126 independent single-domain conditions vs 12 native multi-domain continual streams → **114/126 conditions represent native states that do not exist** | **CRITICAL** |
| D2 | Bootstrap frequency/location: 126 cold bootstraps; native bootstraps once per stream and refines everywhere afterwards | **CRITICAL** |
| D3 | KMeans pool lifetime: no cross-domain pool anywhere in audit → cross-domain pool contamination and domain-transition instability are **structurally unobservable** in this dataset | **CRITICAL** (scientific claims, see §5) |
| D4 | Prompt propagation absent → for non-first domains, native routes with **prompted** features (`doco.py:79-84`) while audit routes with raw features until its own bootstrap completes | **CRITICAL** |
| D5 | Loader `num_workers=4` (native) vs `num_workers=0` + `_WithPaths` (audit); proven order-equal only at 512+512 scale | **MODERATE** (testable, likely benign) |
| D6 | Launcher ambiguity for LAION-C: tracked original `laioncXseverity_octta.sh:15-16` uses beta 0.5 / prompt 8 (audit matches), while untracked `run_doco_benchmarks.ps1:123` Table2 uses beta 0.0 / prompt 9; no completed official Table2 run exists in `reports/phase2_doco_reproduction/` (only `table1/`) | **MODERATE** (canonical LAION config must be stated explicitly) |
| D7 | Log attribution: `logging.basicConfig` runs per condition but attaches handlers only once (`conf.py:362-369`); in `D:\DOCO_ROUTING_AUDIT\runs` the first log file of each pass accumulates all later conditions' config dumps (e.g. `doco_261020_104836_ICPL…txt` = 78 dumps) while 120+ files are 0 bytes; per-condition logs therefore cannot be attributed by filename | **MINOR** (evidence hygiene; caches/meta/state are written directly by `run_audit.py` and are unaffected) |
| D8 | Repo-side status files stale vs `D:\`: `coverage_matrix.csv` = 12 `evaluated` / 114 `not_run`; `audit_integrity.json` `exact_counts.combinations_with_cache = 12` and hashes for 12 only; `README.md` says "12 / 126" — while `D:\DOCO_ROUTING_AUDIT` holds 126 complete. (Stale, not falsified: hashes still verify.) | **MINOR** (must be regenerated before any publication use) |
| D9 | `run_remaining.ps1:30-39` asserts equivalence of one-combination-one-stream with the native protocol — contradicted by native code/launchers; `-Mode Validate` cannot detect D1–D4 | **MINOR** (documentation) |
| D10 | Native-side boundary fingerprints and native per-sample routing decisions were never recorded (§3.3 C) — equivalence can never be proven retroactively from existing artifacts alone | **INHERENT GAP** (requires the smoke test/stream runs) |

### 4.2 Scientific consequences

1. **Headline claim scope.** The 126 caches support: *"under cold-start, single-domain
   execution of native DOCO code (seed 1, official hyperparameters), the cosine+KMeans
   router errs at rates X/Y across 126 (corruption × OOD) cells."* They do **not**
   support: *"these are the routing decisions of the official continual OCTTA
   benchmark"* for 114/126 cells — in the official run those cells are entered with a
   carried prompt and a pre-filled 512-score pool, which changes both routing features
   (`doco.py:79-84`) and the KMeans fit input (`doco.py:96-99`).
2. **Vacuous/unsupported analyses in `README.md`.** (a) "Efek History Pool … pool 512
   mencampur distribusi domain lama dan baru" — no condition contains scores from more
   than one domain, so cross-domain pool mixing is not present in the data;
   (b) "Ketidakstabilan Temporal (error melonjak di transisi domain) = 0" — trivially 0
   because the audit contains **no domain transitions**; (c) the causal note in §8.1
   ("cannot separate prompt adaptation because both run in the continual stream") is
   inconsistent with the executed design (every condition is cold-start). These must be
   retracted or reframed.
3. **What remains solid.** Instrumentation passivity (Gate C), seed/split/batch
   parity, hyperparameter parity, artifact integrity, and per-cell score/boundary
   statistics as *cold-start* diagnostics; the 12 first-position cells as
   *stream-start* candidates (pending S1).
4. **Direction of the expected bias is unknown a priori.** Cold-start routing uses raw
   features + a young pool for the first 8 batches and an adapted prompt afterwards;
   native non-first domains use a mature pool (already 512 at entry) and a prompt
   adapted on *other* corruptions. Whether FR_S/FA_U rise or fall cannot be inferred
   from code — it must be measured (S2 / stream runs). No numeric continuity claim is
   made here.

---

## 5. Minimal remediation plan (no silent repairs, nothing re-run now)

**Step 0 — freeze & document (immediate, no GPU):**
- Record this verdict alongside the artifacts; do not modify or move
  `D:\DOCO_ROUTING_AUDIT`.
- Regenerate (when authorized) `coverage_matrix.csv`, `audit_integrity.json`
  (full 126 hashes), `README.md` so repo-side status matches the 126 completed
  conditions; fix `run_remaining.ps1:30-39` wording ("one combination = native
  protocol" → "one cold-start domain condition").
- State the canonical LAION-C hyperparameter set explicitly (beta 0.5 / prompt 8 per
  the tracked launcher, matching the audit — flag `run_doco_benchmarks.ps1:123` as a
  divergent reproduction variant).

**Step 1 — smoke test (§6) to close D5 and quantify D1/D3/D4.**

**Step 2 — choose one scientific track:**
- *Track A (no re-execution):* publish/reframe as a **cold-start independent-domain
   routing audit**; remove cross-domain claims (§4.2 item 2); optionally keep the 12
   stream-start cells as a "stream-start" appendix after S1 passes.
- *Track B (continual claims):* execute **12 native streams** (6 ImageNet-C + 6
  LAION-C OOD conditions, full `CORRUPTION.TYPE` lists, seed 1, official
  hyperparameters, native reset semantics `octta_main.py:29-41,69`) with a capture
  wrapper that records `id_mask`/`max_cos`/paths per batch (the Gate-C-style passive
  hooks already exist in `run_doco_instrumented.py:122-162`). This reproduces all 126
  domain positions *in their authentic state context*. Estimated cost ≈126 × ~280 s ≈
  **~10 GPU-hours** (median `run_s` from the 126 state files; estimate only — not run).
  Validate by (i) exact match of each stream's domain-0 segment against the existing
  12 first-position caches, (ii) then recompute all boundary-sensitive analyses.

**No changes** to datasets, baselines, method code, or existing audit results; no
re-execution of the 126 conditions in their current shape (it would reproduce the same
mismatch).

---

## 6. Minimal controlled smoke test (if code inspection is deemed insufficient)

Two runs, ~15 min GPU total, all outputs to a scratch directory:

- **S1 — full-scale segment equivalence (closes D5 / requirement 11):**
  `python research_integration/code/run_doco_plain.py --cfg imagenet/cfgs/ood_doco.yaml
  --data_dir D:\datasets\DOCO CORRUPTION.TYPE "['gaussian_noise']" CORRUPTION.SEVERITY "[5]"
  CORRUPTION.OOD_DATASET places365 CORRUPTION.NUM_EX 5000 CORRUPTION.NUM_OOD_SAMPLES 5000
  RNG_SEED 1 TEST.BATCH_SIZE 64 …` (plain harness uses the **original** loader with
  `num_workers=4`). Compare its logits/preds/state against
  `D:\DOCO_ROUTING_AUDIT\cache\imagenet_c_gaussian_noise_places365_sev5_*` using
  `check_equivalence.py`. **Pass = 0 prediction diffs, logits within 1e-5, identical
  state fingerprint** → ordering + instrumentation equivalence established at
  production scale; combined with §1–§3, the 12 stream-start cells become
  protocol-equivalent.
- **S2 — boundary carry-over probe (quantifies D1/D3/D4):**
  a 2-domain run (`TYPE = ['gaussian_noise','shot_noise']`, mini scale e.g.
  NUM_EX=NUM_OOD=512 for speed) driven by the *native* loop semantics
  (`octta_main.py:60-69`) with the passive capture hooks; record at domain-1 entry:
  `len(ood_scores_pool)` (expected 512, carried), `adapted_prompt_stats is not None`
  (expected True), routing-feature source (prompted). Compare the shot_noise-domain
  `id_mask`/`max_cos` sequence against the existing cold-start
  `imagenet_c_shot_noise_*` caches → measures how much of the audit's routing behavior
  diverges from the native continual context. **Any measurable divergence confirms the
  FAIL verdicts for requirements 3–7 and sets the re-execution priority (Track B).**

---

*Audit performed read-only on 2026-10-21. No benchmark executed; no files modified,
moved, or deleted except this report.*
