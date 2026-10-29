# Estimator Gate Report — native pseudo-ID selection vs complete true-known statistics

Read-only measurement from existing certified caches (gateD gaussian / p2 brightness,
seed 1, 156 batches × 64). No DOCO inference, training, oracle reruns, or source changes.
Script: `measure_estimator.py`; per-batch numbers: `estimator_discrepancy.csv`;
integrity: `data_integrity.json`.

## Definitions

Per batch, from synchronized routing-time features (captured in the same forward pass that
produced the mask — `run_doco_instrumented.install_capture`):

- **A** = all true-known (label ≥ 0); **B** = A ∩ native-admitted; **C** = all native-admitted (B + unknown).
- Spaces: **raw** (input of `loss_raw`, `doco.py:117,126-137`, valid all 156 batches) and
  **prompted** (routing-time prompted CLS, pre-step saved prompt — same space as the operative
  `L_stat` estimator `doco.py:382-388`; valid batches 1–155; batch 0 flagged, comp ≡ raw by runner definition).
- Selection = ‖μ_B−μ_A‖₂; contamination = ‖μ_C−μ_B‖₂; total = ‖μ_C−μ_A‖₂ (vector identity total = sel + cont exactly;
  norms do not add → cancellation reported). Std equivalents = per-dim std (unbiased) differences, same norms.
- Scale: ‖σ_A‖ (within-true-known per-dim std L2; median ≈ 29–32). Reference variability:
  (i) sampling null = 95th pct of ‖μ_sub−μ_A‖ over 100 random same-size subsets (K=100, fixed seed);
  (ii) natural drift = ‖per-dim std of μ_A across 156 batches‖; (iii) batch sampling SE = ‖σ_A/√n_A‖.
- Pre-stated decision rule (in script docstring): MEASURABLE if ≥75% of batches exceed the sampling
  null p95 and median ≥ drift; NOT SUBSTANTIAL if ≤50% exceed or median < 0.5×drift; else BORDERLINE,
  reported as **MEASURABLE (marginal)** in the three-way verdict vocabulary.

## Required evidence table (medians over batches; prompted = operative space, raw in parentheses)

| # | Item | Gaussian_noise sev5 | Brightness sev5 |
|---|---|---|---|
| 1 | Mean **selection** discrepancy | **5.06** (4.83) / σ_A = 0.160 (0.158); exceeds sampling null p95 in **81%** (64%) of batches; = 0.80× (0.88×) drift | **3.73** (3.41); 0.119 (0.117) σ_A; exceeds null p95 in **95%** (89%); = 0.62× (0.65×) drift |
| 2 | Mean **contamination** discrepancy | **3.84** (4.06); 0.122 (0.132) σ_A; exceeds null p95 in **0.6%** (11.5%); null p95 median 4.98 (4.73) > actual | **3.18** (3.27); 0.103 (0.112) σ_A; exceeds null p95 in **0%** (6.5%); null p95 median 5.09 (4.88) > actual |
| 3 | **Total** discrepancy + cancellation | **5.56** (5.37); 0.171 (0.175) σ_A; cancellation **38.4%** (38.3%); median sel–cont cosine −0.28 (−0.27); aggregate vectors: ‖sel⃗‖ 1.89, ‖cont⃗‖ 1.64, cos −0.18 → 35.9% systematic cancellation | **4.47** (4.29); 0.143 (0.146) σ_A; cancellation **35.6%** (37.3%); median cosine −0.20 (−0.23); aggregate: ‖sel⃗‖ 1.24, ‖cont⃗‖ 1.50, cos −0.25 → 38.2% |
| 4 | **Std (σ) comparisons** (medians) | sel 5.54 (4.58), cont 2.81 (2.93), total 5.44 (4.54); ≈ 0.17 / 0.09 / 0.17 σ_A | sel 4.07 (3.56), cont 2.32 (2.43), total 4.16 (3.68); ≈ 0.13 / 0.07 / 0.13 σ_A |
| 5 | Counts / class composition | Stream: purity 69.95%, recall 61.26% (reproduced exactly). Per batch: n_A 22–41, n_B 13–29, n_C 19–39; purity 52–89%, recall 40–85%. Classes: 997 in A, **61 classes fully absent from B**; per-class selection recall median 0.667, p10 0.20, min 0 | purity 75.42%, recall 76.70% (reproduced). n_A 22–41, n_B 16–34, n_C 22–46; purity 54–93%, recall 59–100%. Classes: 997 in A, **22 fully absent from B**; recall median 0.80, p10 0.40, min 0 (batch 143: perfect in-batch selection, sel=0) |
| 6 | Valid comparisons | **Valid:** A/B/C in raw (all batches) and prompted (batches 1–155) — both contemporaneous with the mask, both estimator input spaces. **Invalid/missing:** train_info-target distance (arrays not persisted); final-prompt vs online features (temporal mismatch, excluded); k_features comp (final-prompt, excluded); k_features raw (≠ entropy-filtered 300-sample target; not used as population truth per rules) | same |
| 7 | Existing losses/outputs as downstream-harm evidence | **Not valid:** `loss_adapt < loss_raw` on 156/156 batches is in-sample fit of the same admitted set (no counterfactual, no excluded-set evaluation); merged logits mix pre-step ID and post-step OOD branches (documented temporal mismatch, `gate_e_assimilation.md`). No causal harm claim is extractable | same (156/156) |

Sampling-scale context: batch SE of μ_A median ≈ 5.4–5.7 (gaussian) / 5.2–5.5 (brightness);
across-batch drift of μ_A = 5.50–6.31 / 5.25–6.01 — i.e. selection discrepancies (3.7–5.1) sit
at or slightly below one sampling-SE scale, contamination (3.2–3.8) sits below its same-count
replacement null (≈4.7–5.1).

## Validity and missing data

- Synchronization verified: paths/labels/id_mask exact vs meta.jsonl, adaptation_step == batch index (both cells).
- Audit values reproduced exactly (purity/FR_S/FA_U); CSV = 624 rows (2 cells × 2 spaces × 156 batches);
  no batch had n_A/n_B/n_C < 2; only flags: brightness batches 143/154 con_null undefined (excluded-known pool < 2) — explicit.
- **Source-reference channel: INCONCLUSIVE.** `train_info` (std, mean of the 300 entropy-filtered
  source samples actually used by the losses) is not persisted in any artifact (state.json files hold
  only prompt fingerprints; no stat arrays anywhere). The 5000-sample `gateD_k_features.npz` is a
  diagnostic pool with a different selection rule and a non-contemporaneous comp channel; per task
  rules it is not treated as population ground truth and is not used to reconstruct train_info.

## Verdicts (measurement verdicts only — not proof of adaptation harm)

| Channel | Gaussian | Brightness |
|---|---|---|
| Selection-induced discrepancy among true-known | **MEASURABLE (marginal)** — reliably nonzero (81% of batches > sampling null p95 in the operative space) but median magnitude is 0.80× natural drift / 16% of σ_A | **MEASURABLE (marginal)** — 95% of batches > null p95; magnitude 0.62× drift / 12% σ_A |
| Unknown-contamination discrepancy | **NOT SUBSTANTIAL** — within same-count replacement nulls (0.6% of batches exceed p95) | **NOT SUBSTANTIAL** (0% exceed) |
| Source-reference mismatch | **INCONCLUSIVE** — target arrays not persisted | **INCONCLUSIVE** |
| Downstream prompt-update harm from existing artifacts | **INCONCLUSIVE** — no valid counterfactual exists | **INCONCLUSIVE** |

The pre-stated rule classified selection as BORDERLINE in all four (cell × space) combinations;
in the required three-way vocabulary this is reported as MEASURABLE (marginal): valid, reproducible,
structurally systematic (aggregate direction consistent across batches, cos structure negative
→ 36–44% cancellation between selection and contamination vectors), but not large relative to
justified reference variability. Contamination is small even by the weaker sampling null.

## Limitations

Single seed, two severity-5 cells; batch-composition drift is itself large (≈ one sampling SE);
prompted space unavailable for batch 0 (flagged); per-batch μ estimates are noisy at n≈32; norms
hide the negative sel–cont alignment (vectors reported alongside norms); a marginal estimator
bias does not establish any downstream effect — that requires the contracted causal test
(`next_experiment_contract.md`), which is specified but NOT executed.
