# DOCO Component Mechanism Audit

Read-only audit of the original DOCO algorithm (paper: arXiv:2604.21772v1, "Back to Source:
Open-Set Continual Test-Time Adaptation via Domain Compensation"). No DOCO runs, retraining,
inference jobs, sweeps, or modifications to original files were performed for this audit.
All numbers below are either (a) read from existing code, (b) read from the paper, or
(c) recomputed post-hoc from existing certified artifacts (paths given).

## 0. Evidence conventions

Labels used throughout this audit:

- **[OBS-CODE]** — observed directly in original source (file:line verified this session).
- **[OBS-PAPER]** — observed in the paper HTML (arXiv:2604.21772v1, fetched this session).
- **[OBS-DATA]** — measured from existing run artifacts; never simulated or extrapolated.
- **[HYP]** — a mechanically plausible failure whose consequence has *not* been measured.
  Must not be reported as an established problem.
- **[NEEDS]** — neither observed nor measured; a named measurement is required.

### Provenance inventory (existing artifacts used, nothing new executed)

| Artifact | Config | Content |
|---|---|---|
| `research_integration/logs/gateD_full/` + `research_integration/cache/gateD_stream_meta.jsonl`, `gateD_stream_cache.npz` | ImageNet-C `gaussian_noise` sev5, OOD places365, 5000 ID + 5000 OOD, seed 1, batch 64 | Per-sample routing trace (label, pred, id_mask, adaptation_step) + per-sample max_cos/logits/losses, 156 batches (9984 samples after `drop_last`) |
| `research_integration/logs/p2_brightness_full/` + `cache/p2_brightness_meta.jsonl`, `p2_brightness_stream.npz` | Same protocol, `brightness` sev5 | Same structure |
| `cache/gateC_instr_meta.jsonl`, `gateC_instr_cache.npz` | Smoke: 512 + 512, `gaussian_noise` sev5 | Same structure, 16 batches |
| `research/doco_ksu_diagnostic/metrics.json` | Cohort K/S/U = 200/200/200, source statistics from only 8 samples, `gaussian_noise:5` | FR_S/FA_U/AUROC; **degraded config, not benchmark-representative** |
| `reports/phase2_doco_reproduction/.../doco_261016_225543_ICPL_ID5k-OOD5k_L8.txt` | Official protocol, OOD places365, 15 corruptions | Per-domain aggregate metrics only (ACC + 4-score AUC/H at `octta_metrics.py:252-273`); no per-sample routing |
| `research_integration/reports/*.md` (13 files) | — | Prior audits: Gate D/E/F, P2, instrumentation equivalence, novelty mapping, method decision |

Instrumentation equivalence of the runner used for the trace runs is documented in
`research_integration/reports/instrumentation_equivalence.md` **[OBS-DATA, prior report]**.
The recomputations used for this audit are defined exactly in section 0.1.

### 0.1 Measurement definitions (so every number here is reproducible from the caches)

For a trace run with per-sample fields `label` (≥0 = shifted-known "S", −1 = unknown "U"),
`id_mask` (True = admitted to adaptation), `pred`, and `max_cos`:

- **FR_S** (false-rejection of shifted-known from adaptation) = |S ∧ ¬id_mask| / |S|
- **FA_U** (false-admission of unknown into adaptation) = |U ∧ id_mask| / |U|
- **Purity** of the adaptation set = |S ∧ id_mask| / |id_mask|
- **ID recall** = |S ∧ id_mask| / |S|
- **Routing score AUROC** = AUROC(U vs S, score = (1 − max_cos) × 100), i.e. the exact score
  the algorithm computes at `doco.py:112`
- **Per-batch** = batches of 64 by stream order (`index // 64`; loader uses shuffle + `drop_last`,
  `octta_data.py`), matching the 156 batches recorded in `state.json`.

## 1. Paper algorithm ↔ code correspondence (verified)

| Paper (App. A.1 "Algorithm 1 DOmain COmpensation") | Code | Status |
|---|---|---|
| L1: Xavier-init prompt | `vpt.py:22-26` | matches |
| L3-5 (t=1): raw features, prototypical distances (Eq. 9), KMeans K=2 **on current batch** (Eq. 11) | `doco.py:75-92` (raw features when no adapted prompt), `doco.py:112`, `doco.py:94-106` | **diverges**: code pools up to `gmm_pool_size=512` historical scores (`doco.py:51,96-99`) before KMeans; paper pools nothing in Algorithm 1 and App. B.3 describes the FIFO buffer as a small-batch stabilizer "disabled in all main results" [OBS-PAPER] |
| L6: predict B̂₁^ID with the **raw** model | `doco.py:170-203` returns outputs from the *prompted* warmup loop (last inner forward) | **diverges** (first-batch ID branch only) [OBS-CODE] |
| L7-9: 50 gradient steps on L_DOCA | `warmup_step = cfg.OPTIM.STEPS = 50` (`octta_methods.py:151`) | matches |
| L13-15 (t≥2): routed features, KMeans on current batch S_t | `doco.py:75-92` uses saved prompted CLS; KMeans over pool | **diverges** (pooling, as above) |
| L16: predict ID with current p_t (pre-step) | `doco.py:398` computes output before `optimizer.step()` at `doco.py:400-401` | matches |
| L17: exactly one gradient step | `refine_step = 1` hardcoded (`doco.py:31`), loop `doco.py:153` | matches |
| L18: predict OOD with p_{t+1} (post-step) | `_infer_ood` called after adaptation (`doco.py:264`) | matches |
| — | EMA update of stored prompt stats (`doco.py:65-73`) | **not in paper**: the strings "EMA", "exponential", "moving average", "momentum" have 0 occurrences in the paper text [OBS-PAPER] |

Conf/GUI defaults verified from the gateD config dump and `conf.py`: batch 64, LR 0.1 (AdamW),
`STEPS 50`, `WD 0.01`, `DOCO_BETA 0.5`, `DOCO_PROMPT_NUM 8`, `DOCO_EMA_ALPHA 0.999`,
`DOCO_GMM_POOL_SIZE 512`, `SRC_NUM_SAMPLES 300`, `RNG_SEED 1` **[OBS-CODE/OBS-DATA]**.

## 2. C1 — ID/OOD routing (sample splitting, module "S")

**What it does.** Every batch is hard-split into an adaptation set (x_id) and an
excluded set (x_ood). The split mask is the single gate that decides whose samples
produce gradients for the prompt.

**Mechanism & math (code).**
1. Routing feature = CLS token: raw (`forward_raw_features`, `vpt.py:88-100`) for the
   first batch; **prompted** CLS (saved prompt loaded into the model) for every later batch —
   `doco.py:79-84`.
2. Similarity to frozen classifier head weights: `max_cos = max_c cos(z, w_c)` —
   `doco.py:86-91`, prototypes = `model.vit.head.weight` (`doco.py:77`).
3. Score: `ood_scores = (1 − max_cos) × 100` — `doco.py:112`.
4. Admission: scores of the current batch are appended to a `deque(maxlen=512)`
   (`doco.py:51,96`); `KMeans(n_clusters=2, random_state=0, n_init=10)` is fit on the
   **pooled** scores; the lower-score cluster is labeled ID — `doco.py:94-106`.
   No minimum pool size, no class-balance constraint, no calibration step
   (the App. B.3 small-batch stabilizers — FIFO 64, min-1-ID-sample, reg only when ≥2 ID —
   are described there as disabled in main results [OBS-PAPER]).

**Assumptions (implicit).** (a) The frozen-head max-cosine score separates shifted-known
from unknown well enough for a *unsupervised 2-cluster* cut; (b) the mixture over the
512-score history is still bimodal/stationary while the prompt (and hence the score
distribution) changes batch to batch; (c) admission errors are tolerable downstream
because the structural regularizer protects alignment (the paper's explicit argument for
"no collapse" when the split is wrong, Sec. 5.3).

**Failure modes.**
- High FR_S: shifted-known excluded from learning → their accuracy stagnates; they are
  still *inferred* through the OOD branch (`doco.py:264`), so this is an
  *estimation* exclusion, not a prediction exclusion.
- High FA_U: unknown samples enter `x_id` → the alignment loss (Sec. 3 below) pulls
  unknown semantics toward source statistics — exactly the contamination App. A.2 claims
  to avoid ("avoids back-propagating through likely OOD samples" — a claim conditioned
  on admission quality, which the paper never measures).
- Pool staleness / feedback: after the first adaptation, routing scores are
  computed *with the very prompt that admission errors helped train* (**closed loop**);
  the 512-pool mixes score regimes from ~512 samples ≈ 8 batches of history.
  → all consequences **[HYP]** until measured.

**Paper evaluates?** Component on/off only: Table 4 (S/O/R ablation; P-column H-scores:
none 64.0 → S-only 65.1 → R-only 67.6 → S+R 65.9 → S+O 68.5 → full 70.1; single runs,
no variance). Qualitative bimodality: Fig. 4 t-SNE. Batch-size sensitivity: Fig. 7b.
**Never reported:** split purity/recall, FR_S/FA_U at the native operating point,
routing calibration, an oracle-split control, per-batch routing trajectories,
routing behavior across domain transitions. (Verified against the full paper text.)

**Existing evidence [OBS-DATA]** (recomputed per section 0.1):

| Metric | gateD `gaussian_noise` | p2 `brightness` | gateC smoke (512+512) | ksu diagnostic (degraded) |
|---|---|---|---|---|
| Analysed samples / batches | 9984 / 156 | 9984 / 156 | 1024 / 16 | 600 |
| Share admitted to ID | 43.79% | 50.85% | 45.51% | — |
| **Purity** (S \| admitted) | **69.95%** | **75.42%** | 68.24% | — |
| ID recall | 61.26% | 76.70% | 62.11% | 33.0% |
| **FR_S** | **38.74%** | **23.30%** | 37.89% | 67.0% |
| **FA_U** | **26.32%** | **25.00%** | 28.91% | 19.5% |
| Routing score AUROC | 0.7251 | 0.8248 | 0.7148 | 0.6524 |
| Per-batch AUROC min (batches < 0.6) | 0.562 (3/156) | 0.691 (0/156) | 0.594 (1/16) | — |
| S accuracy: admitted vs excluded | 81.07% (n=3058) vs 33.14% (n=1934) | 88.14% (n=3829) vs 52.62% (n=1163) | 80.50% vs 29.90% | — |

Consistency checks: gateD cell S-accuracy = 62.50%, matching the official reproduction's
`[gaussian_noise5]: ACC=62.50%` (official log); recomputed routing AUROC 0.7251 matches the
prior Gate D report's `D0_routing AUROC 0.727` (`gate_d_ananc_diagnostics.md`).
Prior report also shows the best tested S/U score on this cell is **entropy 0.740**
(then NCM-comp 0.745), while the router uses proto distance 0.727 **[OBS-DATA]**.

**Missing evidence [NEEDS].** (i) Causal effect of split errors on ACC/AUROC/H —
oracle-split upper bound not run (this is the bounded diagnostic in
`decisive_diagnostic_plan.md`); (ii) routing traces across domain transitions
(official 15-corruption logs are aggregate-only; trace runs are single-domain);
(iii) FR_S/FA_U decomposition cost (include-S vs exclude-U arms — planned in the
same diagnostic); (iv) pool-staleness effect (compare batch-only vs pooled KMeans
— a *measurement* run, would require approval).

## 3. C2 — Domain compensation (alignment loss + structural regularizer, modules none/"R")

**What it does.** The prompt is trained to make CLS features of the admitted subset match
cached source statistics, while a regularizer preserves the batch's pairwise geometry.

**Mechanism & math (code).**
- Source statistics: `obtain_src_stat` (`doco.py:283-323`) — ImageNet train split,
  batch 64, entropy filter `ent < log(1000)/2 − 1` (`doco.py:307`), default 300 samples,
  D = 768, stored as `(std, mean)` via `torch.std_mean` (`doco.py:321`).
- Alignment loss on **admitted** CLS features only (`doco.py:385-388`):
  `L_stat = ‖σ_batch − σ_S‖₂ + ‖μ_batch − μ_S‖₂`.
- Structural regularizer (`doco.py:391-394`): `L_reg = ‖S_prompted − S_raw‖_F` where S is
  the pairwise cosine-similarity matrix; skipped when ≤1 sample or β ≤ 0.
- Total: `L = L_stat + β·L_reg`, β = `DOCO_BETA = 0.5` (`doco.py:396`).
- Raw-feature counterpart `loss_raw` on the same admitted subset (`doco.py:126-137`);
  `loss_new ≡ loss_raw` (dead field, `doco.py:251`).

**Assumptions.** (a) 300 entropy-filtered source samples give an unbiased (μ,σ) reference;
(b) matching batch mean/std of *admitted* features recovers source semantics — which
presupposes admission is mostly correct (App. A.2: "estimate δ_t using only likely ID");
(c) a plain (non-robust) MSE-style norm is safe under partial contamination;
(d) freezing the head + preserving pairwise geometry (R) prevents OOD semantics from
being pulled to source (paper's Sec. 5.3 "no collapse" argument).

**Failure modes.**
- Contamination: with FA_U ≈ 25-26% of the adaptation set being unknown
  **[OBS-DATA, both trace cells]**, `L_stat`'s target is computed over a ~30% unknown
  mixture → pulled toward source stats **[HYP: mechanism observed, harm not measured]**.
- Exclusion/selection bias: admitted S are the *easy* samples (81% vs 33% accuracy,
  gateD) → the prompt is fit on the subpopulation that least needs compensation
  **[OBS-DATA for the accuracy asymmetry; HYP for the "needs" claim]**.
- Non-robust estimator: plain L2 norms of mean/std have unbounded influence under
  contamination **[HYP]**.
- Underflow edge: if ≤1 sample is admitted, adaptation is skipped entirely
  (`doco.py:248` with `min_samples_for_adapt = 1`, `doco.py:36`) — never observed in the
  trace runs (min per-batch admitted share 29.7%) **[OBS-DATA]**.

**Paper evaluates?** Component on/off: Table 4 rows "w/o S.O" (R only, P 67.6) and
"w/o R" (S+O, P 68.5) — R's marginal +1.6 H **[OBS-PAPER]**. Alignment trajectory:
Fig. 4c / App. A.3 first-batch L_stat with vs without prompt across domain transitions
(positive transfer reported). Sensitivity: Fig. 7a (β × L plateau). **Never reported:**
per-sample or per-stratum alignment (admitted-S vs excluded-S vs admitted-U),
robust-vs-plain estimation, contamination rates in the adaptation set, per-loss
(L_stat vs L_reg) trajectories over the stream.

**Existing evidence [OBS-DATA].** `loss_adapt < loss_raw` on 156/156 batches in both
trace cells (in-sample alignment benefit of the prompted features on the admitted subset).
Prior Gate D: compensation improves prototype scorers (NCM 0.729→0.745, AnaNC 0.721→0.738)
but compensation-*response deltas* carry no S/U information (D3a 0.527, D3b 0.566 ≈ chance);
Gate E: final-prompt compensated features raise novel acceptance 0.163→0.210 while lowering
purity 0.903→0.812 (`gate_e_assimilation.md`).

**Missing evidence [NEEDS].** Oracle-split arm shows the joint cost of C1 errors *through*
C2 (the exclude-U / include-S decomposition arms in the diagnostic plan); per-stratum
alignment statistics would require one additional logged pass over existing caches
(meta/npz do not store per-sample losses — only per-batch `losses_raw/new/adapt`).

## 4. C3 — Prompt lifecycle (creation, EMA, persistence, reset)

**What it does.** One prompt tensor (L=8 soft prompts) is created on the first batch that
admits >1 sample, then refined one step per batch; its associated stats are stored in
`adapted_prompt_stats = [mean, std, prompt]`.

**Mechanism & code.**
- Bootstrap (first ID batch): restore full model+optimizer snapshot
  (`doco.py:171-177`), rebuild optimizer (`doco.py:179`; `_build_prompt_optimizer`
  = fresh AdamW with only LR, `doco.py:62-63`), run `warmup_step = 50` inner steps
  (`doco.py:187`), then store stats where **mean/std are the RAW (unprompted) batch
  statistics** (`doco.py:198-202`) — not the adapted ones.
- Refine (every later batch): reset `model.prompts` to the **stored** prompt
  (`doco.py:141`), rebuild the optimizer **fresh each batch** (AdamW moments discarded,
  `doco.py:143`), take exactly 1 step (`doco.py:31,153`), then update stored stats with
  `new = (1−α)·old + α·value`, α = 0.999 (`doco.py:65-73`).
  Arithmetic consequence: the stored value retains only **0.1%** of history — the "EMA"
  is effectively "keep the latest value", and the paper never specifies any EMA
  (0 occurrences) **[OBS-CODE + OBS-PAPER]**.
- Read path: only `adapted_prompt_stats[2]` (the prompt tensor) is ever read
  (`doco.py:56-57`); slots [0] and [1] (mean/std) are write-only state
  **[OBS-CODE]**.
- Persistence/reset: `reset_model_if_needed(model, i_x)` is called with the corruption
  index and resets **only at i_x == 0** (`octta_main.py:29-40,61-69`); model state,
  prompt, and score pool therefore persist across all 15 corruptions within a severity
  run (the continual setting); `DOCO.reset()` (clears prompt stats + pool,
  `doco.py:327-335`) is not invoked between domains. A stale comment at
  `octta_main.py:68` ("Set i_x = 0 here to force single-domain evaluation") does not match
  the executed code.

**Assumptions.** (a) The prompt that compensated domain t remains a good *initialization*
and *routing reference* for domain t+1; (b) one AdamW step with reset moments is a stable
update rule; (c) stats smoothing matters (implementation makes it a no-op).

**Failure modes.** Cross-domain negative transfer / routing drift after transitions
**[HYP]** — no routing traces exist across transitions (trace runs are single-domain;
official logs are aggregate-only). Within-cell trend evidence is weak: FR_S vs batch-index
correlation +0.13 (gaussian) and −0.19 (brightness), FA_U +0.04 / +0.20 — i.e. no monotonic
degradation within a single domain **[OBS-DATA]**.

**Paper evaluates?** Cross-domain *alignment*: App. A.3 (first target batch of each
transition, L_stat with vs without prompt — prompt transfer reported as beneficial).
Outcome-level continual behavior: Fig. 5a (per-domain accuracy), Fig. 5b (order robustness).
**Never reported:** EMA (absent from paper), routing quality before/after transitions,
prompt-vs-raw counterfactual per sample, optimizer-state reset effects.

**Missing evidence [NEEDS].** Pre/post-transition routing statistics need a bounded
instrumented run spanning ≥2 domains (out of scope for the current no-rerun audit;
would require approval).

## 5. C4 — Intra-batch propagation & inference timing (module "O")

**What it does.** After the prompt update on x_id, the *same* updated prompt is used to
infer the excluded samples; outputs are merged by the mask.

**Mechanism & code.** `forward` (`doco.py:236-281`): split → (adapt on x_id if >1 sample)
→ `_infer_ood(x_ood)` runs **after** adaptation (`doco.py:264`) in eval/no_grad →
`_merge_outputs` (`doco.py:221-234`) places ID logits (pre-step prompt in refine;
last-warmup-step prompt in bootstrap) and OOD logits (post-step prompt) into their slots.
Adaptation timing asymmetry inside a batch is *by design* and matches Algorithm 1
L16-18 **[OBS-CODE + OBS-PAPER]**; first-batch ID predictions differ from the paper
(L6 says raw model; code returns prompted outputs — Sec. 1).

**Assumptions / paper's stated intent (App. A.2).** The prompt is meant to encode a batch-
shared shift δ_t so that φ(x; p_{t+1}) ≈ φ(x) − δ_t "for both ID and OOD candidates from
the same batch" — i.e. propagation is a *designed feature*: excluded samples receive
compensation without contributing gradients. Conditional on a correct split, this is the
paper's contamination firewall; conditional on a wrong split, misrouted S are inferred with
a prompt they did not train, and misrouted U *did* train it.

**Failure modes.** Misallocation of the compensation (per-branch benefit/harm by true
state) **[HYP]** — the merged per-sample logits needed for a retrospective benefit/harm
readout *are* stored in `gateD_stream_cache.npz` (`raw_cls`, `comp_cls`, `logits`) and
could support a bounded post-hoc analysis, but no such analysis exists yet
(`gate_e_assimilation.md` is pool-level, not per-sample-harm).

**Paper evaluates?** Module on/off: Table 4 (marginal O ≈ +4.2 H given S+R:
w/o O 65.9 → full 70.1 in P). **Never reported:** per-sample propagation benefit/harm,
branch-wise accuracy stratified by routing decision, timing-consistency checks.

## 6. Cross-cutting divergences (code vs paper), all [OBS-CODE + OBS-PAPER]

1. **Score pooling**: code pools 512 historical scores before every KMeans
   (`doco.py:51,94-106`); Algorithm 1/Eq. 11 split the current batch only; App. B.3
   describes the FIFO buffer as disabled in main results. (The official reproduction
   protocol snapshot follows the *code* — `gmm_pool_size 512`.)
2. **EMA of stored prompt stats** (`doco.py:65-73`): absent from the paper entirely;
   with α = 0.999 as written it retains 0.1% of history (near no-op smoothing).
   Slots [0]/[1] are write-only.
3. **First-batch ID predictions**: paper L6 raw model; code prompted (post-warmup) outputs.
4. **Optimizer state**: rebuilt fresh on every refine batch (`doco.py:143`) — Adam
   moments never carry across batches (paper silent).
5. **Bootstrap stats initialization**: stored mean/std are the raw batch's, not the
   adapted batch's (`doco.py:198-200`) (slots that are never read, so currently inert).

None of these divergences is asserted to hurt performance — they are code-verified facts
whose consequences are **[HYP]** at best; (1) and (2) are candidates for the diagnostic
agenda only after the split-quality gate is resolved.

## 7. Instrumentation gap table

| Question | Answerable from existing artifacts? | If not, minimum extra instrumentation |
|---|---|---|
| Native split quality (purity/FR_S/FA_U/AUROC) | **Yes** — done (Sec. 2) | — |
| Split quality per batch / per stream position | **Yes** (trace runs) | — |
| Routing across domain transitions | No (trace runs single-domain; official logs aggregate) | instrumented run over ≥2 corruptions (approval required) |
| Causal cost of split errors on ACC/AUROC/H | No (needs counterfactual) | oracle-mask arm, `decisive_diagnostic_plan.md` |
| Per-sample prompt benefit/harm (counterfactual logits) | Partial — `raw_cls`/`comp_cls`/`logits` exist for whole-stream final prompt only, with documented temporal mismatch (`gate_e_assimilation.md`) | pre/post-step logit pairs per batch (one flag in the instrumented runner) |
| Pool staleness effect (512-pool vs batch-only) | No | one measurement run with pool logging (approval required) |
| Per-sample losses (contamination analysis) | No — only per-batch `losses_*` | optional per-sample loss dump |

This document contains no hypothetical failure stated as fact: every consequence that
lacks measurement is marked **[HYP]** or **[NEEDS]**.
