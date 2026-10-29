# Decisive Diagnostic Plan (ONE bounded experiment)

Purpose: resolve the single causal unknown that the ranking
(`bottleneck_ranking.md` #1/#2) turns on —

> **Do DOCO's split errors (purity ≈ 70-75%, FA_U ≈ 25-26%, FR_S ≈ 23-39% at the native
> operating point) actually cost headline metrics (ACC / AUROC / H-score)?**

This document is a *plan*. Per task constraints, nothing here has been executed, and no
implementation of any improvement may start before the pre-registered gate below is met.

## 1. Design summary

**Type:** oracle-mask counterfactual (upper-bound arm) against the untouched native control,
on the native DOCO protocol, one primary cell + one conditional confirmation cell.

**Why an oracle arm and not an offline replay:** the split is inside a closed loop —
`id_mask` → adaptation set → prompt update → next batch's routing features
(`doco.py:79-84`) and score pool (`doco.py:96`). Offline replay of alternative masks on
stored logits cannot capture this feedback; a counterfactual *run* is the minimum valid
instrument.

**Why not anything else:** full DOCO benchmark rerun (forbidden), A/B/C class expansion
(forbidden), AnaNC/OFCL retraining (forbidden), VLM inference (forbidden), parameter or
threshold sweeps (forbidden), modifications to original `imagenet/` files (forbidden).

## 2. Cells, arms, sample sizes

### Stage 1 — primary cell (pre-registered, always executed if approved)

Cell (identical to the existing gateD control): ImageNet-C `gaussian_noise` severity 5,
**5000 ID + 5000 OOD (places365)**, `RNG_SEED 1`, batch **64**, `drop_last` →
**9984 analysed samples = 156 batches**, fresh model state (first corruption, no prior
domain), all DOCO hyperparameters at protocol values (β 0.5, L 8, warmup 50, refine 1 step,
LR 0.1 AdamW, pool 512, EMA 0.999, src stats 300).

| Arm | Mask rule inside each batch | GPU | Label use |
|---|---|---|---|
| **A0 control (native)** | algorithm's own KMeans split (`doco.py:94-106`) — **reuses the existing gateD artifacts, no rerun** | 0 | none |
| **A1 oracle-admission** | `id_mask := (label ≥ 0)` (all shifted-known admitted, all unknown excluded) | ~6 min | labels enter **only** the mask |
| **A2a include-S (channel: FR_S)** | `id_mask := native OR (label ≥ 0)` (only FR_S removed) | ~6 min | mask only |
| **A2b exclude-U (channel: FA_U)** | `id_mask := native AND (label ≥ 0)` (only FA_U removed) | ~6 min | mask only |

Everything else in A1/A2a/A2b is byte-identical to A0: score computed and logged
unchanged, KMeans still executed and logged (its output overridden only at the mask
assignment), losses/optimizer/evaluation untouched, outputs merged by the overridden mask
exactly as the native merge (`doco.py:221-234`).

Implementation stays outside original code: a wrapper in
`research_integration/code/` monkey-patches `DOCO._split_batch` (or `_predict_id_mask`)
and the runner threads the current batch's labels to it; the native `imagenet/` tree is
not modified. Outputs written in the same format as `gateD_stream_meta.jsonl` /
`gateD_stream_cache.npz` under new arm-prefixed names.

### Stage 2 — confirmation cell (conditional; controls already exist)

Same arms rule applied to the existing **p2 `brightness` cell** (also 5000+5000, seed 1,
156 batches): only **A1'** is run (control = existing `p2_brightness_*` artifacts, 0 GPU).
Trigger: run A1' whenever stage 1 does not *fail* (see stopping rules). Purpose: prevent a
single-cell verdict — prior reports (`failure_analysis.md`) explicitly flag single-cell
conclusions as a limitation.

**Arm order:** A1 → (if not failed) A2a + A2b → (if not failed) A1'.

## 3. Controls and validity anchors

1. **A0 = existing native run** (`logs/gateD_full/`, caches in `cache/gateD_stream_*`),
   config dump in its log matches the protocol (verified: 5000/5000, sev 5, seed 1,
   batch 64, DOCO defaults). Runner equivalence: `reports/instrumentation_equivalence.md`.
2. **Reproducibility anchor:** two independent native runs already agree exactly on the
   cell's S-accuracy (official log `[gaussian_noise5]: ACC=62.50%` = gateD recomputed
   62.50%), so A0 is treated as a stable control; nevertheless all verdicts use a
   **±0.5 pt noise band**.
3. **Metric identity:** every arm is read out with the same definitions as A0
   (`component_mechanisms.md` §0.1 + the official `get_metrics` outputs
   `octta_metrics.py:134-273`), computed retrospectively from each arm's caches.
4. **Oracle semantics:** labels in A1/A2a/A2b influence *only* the adaptation mask.
   Evaluation labels are used the same way the native protocol already uses them
   (`octta_metrics.py:170`). No threshold, no calibration, no hyperparameter is fitted;
   no arm is selected or tuned. Oracle arms are **upper bounds and are never to be
   reported as DOCO performance or as a deployable method.**

## 4. Metrics and pre-registered verdict rules

**Primary (per arm, vs A0):** Δ ACC (known stratum), Δ energy AUROC (paper-default score,
C.4), Δ energy H-score. Entropy AUROC reported alongside (it is the better score on this
cell, 0.7391 official).

**Secondary (channel attribution):** per-arm admitted share / purity (trivial in oracle
arms), Δ of S-accuracy for admitted vs excluded strata, prediction-flip counts vs A0,
per-batch `loss_raw`/`loss_adapt` trajectories, A2a/A2b decomposition shares
`ΔH(A2a)/ΔH(A1)` and `ΔH(A2b)/ΔH(A1)`.

**Pre-registered gates:**

| Outcome | Rule | Consequence |
|---|---|---|
| **GO (implementation gate)** | `ΔH(A1−A0) ≥ +2.0` on gaussian **and** `ΔH(A1'−A0') ≥ +1.0` on brightness, with `ΔAUROC ≥ +1.0` or `ΔACC ≥ +3.0` on gaussian | Split quality is a causal bottleneck → proceed to the improvement work in `research_direction_decision.md`; use A2a/A2b shares to target recall (exclusion) vs precision (contamination) |
| **Channel split** (informative in GO case) | Whichever of A2a/A2b recovers the larger share of A1's ΔH | Scopes the improvement: admission recall vs admission precision |
| **Classification-only outcome** | `ΔACC ≥ +3.0` but `ΔAUROC ≤ +0.5` | Routing errors cost classification but not detection; improvement claims restricted to ACC/H accordingly |
| **NO-GO** | `ΔH(A1−A0) ≤ +1.0` (±0.5 noise band) on gaussian | Split errors are real but not costly under the native protocol on this cell → deprioritize routing (#1/#2 fall); no implementation; attention moves to bottleneck #3, which must first gather its own transition evidence |
| **AMBIGUOUS / cell-specific** | gaussian `+1.0 < ΔH < +2.0`, or GO on gaussian but `ΔH(A1'−A0') ≤ +1.0` on brightness | Report honestly as cell-dependent; **no implementation**; document and stop |

Nothing outside this table may be used to justify starting implementation.

## 5. Stopping rules (hard)

1. Exactly **one seed (1), one severity (5), two cells max, ≤ 4 GPU runs total**
   (A1, A2a, A2b, A1′); A0 needs no run.
2. Stop immediately after a stage-1 NO-GO; A2a/A2b/A1′ are not run.
3. One retry per arm on infrastructure failure only (precedent: T1 textures/sun
   exit-code failures); after two failures of the same arm, abort and report the
   diagnostic incomplete — no substitute arm.
4. No hyperparameter changes, no additional cells, no additional scores, no sweep of any
   kind, no method variants. The A2a/A2b arms are *decompositions of the oracle*, not
   candidate methods.
5. Analysis only after all scheduled arms finish (no interim GO decisions).

## 6. Compute estimate

- Measured reference: native stream ≈ 288 s (156 batches) + ≈ 60-90 s build/eval →
  **≈ 6 min per run**, VRAM ≈ 4.5 GB (4467 MiB recorded), prompt-only training (no
  retraining of any model).
- Stage 1: A1 + A2a + A2b ≈ **18 min GPU**; Stage 2: A1′ ≈ **6 min**;
  **total ≤ ≈ 25 min GPU**, CPU post-hoc analysis < 5 min (same recomputation code
  pattern as `component_mechanisms.md` §0.1).
- No new datasets, no downloads, no VLM, no AnaNC/OFCL activity.

## 7. What this diagnostic does NOT test

- Alternative scores/thresholds (those belong to implementation-time baselines, not the
  oracle question).
- Cross-domain transition behavior (bottleneck #3) — needs its own multi-domain
  instrumented run, out of scope here.
- Other severities, OOD sets, seeds, batch sizes (excluded by stopping rules; also
  largely ablated in the paper).
- Whether any *label-free* method can approach the oracle — that is the implementation
  question, tested later against the simplest baselines in
  `research_direction_decision.md`.

## 8. Required evidence before implementation (feeds doc 5)

Implementation may start only with: (i) GO verdict on gaussian, (ii) confirmation A1′ ≥ +1.0
H on brightness, (iii) channel attribution recorded (A2a/A2b shares). All three are
produced by this one bounded experiment. If any fails, the recommendation in doc 5
lapses to its stated fallback.
