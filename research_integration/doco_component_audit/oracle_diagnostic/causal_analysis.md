# Oracle-routing causal diagnostic — analysis

Protocol: `protocol_freeze.json` (frozen before any run). Plan: `../decisive_diagnostic_plan.md`.
Executed 2026-10-18, seed 1, gaussian_noise sev5, ImageNet-C 5000 + Places365-C 5000, batch 64, drop_last → 9984 samples / 156 batches. Control: existing gateD full run (verified equivalence; smoke A0 was bitwise-identical to gateD on the first 3 batches: mask/pred agreement 100%, logits max-abs-diff 0.0).

## 1. What was run

| Arm | Mask rule | Status |
|---|---|---|
| A0 (control) | native DOCO `_predict_id_mask` | existing gateD artifacts (replay not needed: stage-1 NO-GO) |
| A1 | true shifted-known mask (label 0..999) | **run, 156/156 batches, 312.1 s, peak 4653 MiB** |
| A2a / A2b / A1p | FR_S-only / FA_U-only / brightness | **not run — pre-registered stage-1 NO-GO stop** |

Patch boundary: `method.doco.DOCO._predict_id_mask` only; original method (score pool + KMeans) executes first every batch, its native mask is then combined per arm; labels enter only the oracle mask construction. In-run native-mask purity under A1's own diverged trajectory: 67.39% (vs 69.95% in the A0 trajectory — expected, the OOD pool evolves differently once the mask changes). Batch-0 native mask and scores were asserted identical to A0 (smoke).

## 2. Readout A — native merged output (total effect)

Metrics mirror `imagenet/octta_metrics.py:134-228`; deltas in percentage points vs A0 gateD.

| run | ACC | AUROC-energy | AUROC-entropy | H-energy | H-entropy |
|---|---|---|---|---|---|
| A0 gateD | 62.50 | 72.66 | 73.91 | 67.20 | 67.73 |
| **A1 oracle** | **61.38** | **75.31** | **75.39** | **67.64** | **67.66** |
| Δ (A1−A0) | **−1.12** | **+2.65** | **+1.48** | **+0.44** | **−0.06** |

Stage-1 gate (frozen): ΔH-energy = **+0.44 pt ≤ +1.0 pt → NO-GO**. The value also lies inside the ±0.5 pt noise band, i.e. consistent with no H-score effect. Gate decision: **STAGE1_ONLY / NO-GO**; no GO overall assessment (brightness arm not authorized after NO-GO).

Prediction churn: 2772/9984 predictions differ from the A0 control (27.8%); 3355/9984 samples flipped mask status vs the in-run native mask (33.6%). The oracle intervention is far from inert — it changes the trajectory substantially, yet nets out near zero on H.

## 3. Causal interpretation (within the frozen question)

**Q1 — Do native ID/OOD sample-selection errors causally reduce ACC / AUROC / H-score?**

- **H-score: no actionable reduction.** Even the total oracle correction (perfect mask every batch, upper bound over any deployable router) yields only +0.44 pt — below the +1.0 pt continuation threshold and inside the noise band. The audit's hypothesis that selection errors are the dominant *recoverable* H bottleneck is **not causally supported** at the oracle upper bound on this cell.
- **AUROC: yes, a real reduction exists (+2.65 pt).** Removing unknown contamination (and recovering excluded knowns) from the ID branch measurably improves energy-based detection. This is the one channel where native selection errors are demonstrably costly.
- **ACC: the opposite direction (−1.12 pt).** Correcting the selection *slightly hurts* known-class accuracy. Under the oracle mask the refine pool admits all shifted-knowns including the hard/low-confidence FR_S group (audit: excluded-S acc ≈ 33% vs admitted ≈ 81%); pseudo-label refinement on these samples appears net harmful for classification, while the native split's exclusion of them acts as an implicit hard-sample filter. Some of the "errors" audited in `failure_evidence_matrix.md` are therefore *load-bearing*, not pure loss — consistent with the audit's own hard-sample-selection secondary interpretation, now with causal support from the ACC sign.

**Q2 — Dominant mechanism: FA_U (contamination) vs FR_S (exclusion)?**

**Not established by design.** Channel attribution requires the A2a/A2b split, which the frozen protocol schedules only after a stage-1 GO; the NO-GO stop precludes it. The observed pattern (AUROC up under total correction, ACC down) is *consistent with* FA_U correction driving the detection gain while FR_S admission costs accuracy, but this is a hypothesis, not a gate-confirmed attribution. It must not be reported as a causal finding.

## 4. Readout B — branch-independent probe (accumulated-state effect)

**INCONCLUSIVE / not assessed.** The existing A0 gateD caches contain no probe outputs at the frozen positions; the single authorized matched native replay was only justified when a Readout-B comparison would feed the decision, and the pre-registered NO-GO stop ends execution before that question becomes relevant. A1 probe artifacts were recorded (625 fixed samples, positions after batches 0/38/77/116/155, `PromptViT.forward` under no_grad, live-prompt fingerprint unmutated at every position — `branch_independent_probe.csv`): A1 probe H-energy rises 65.0 → 72.2 (batch 116) then settles at 70.5, AUROC-energy 70.8 → 81.8. Without a matched A0 probe these absolute trajectories cannot be differenced; no adaptation-specific claim is made.

## 5. Confounders and limitations (pre-declared)

- Single cell (gaussian sev5), single seed — thresholds were frozen as practical decision criteria, not significance tests; no claim beyond this cell/seed.
- Readout A is the total effect of a diverged closed-loop trajectory (mask decisions change the OOD pool and EMA stats from batch 1 on); per-sample counterfactuals are not isolated.
- Oracle labels are unavailable in deployment; all numbers are diagnostic upper bounds.
- H-energy and H-entropy disagree in sign (+0.44 vs −0.06), reinforcing "no H effect" rather than weakening it.
- The ACC cost could in principle interact with refine hyperparameters (loss margins etc.); tuning was excluded by protocol.

## 6. Answers to the frozen questions (verbatim mapping)

1. Do errors in DOCO's native ID/OOD sample selection causally reduce ACC, AUROC, or H-score? → **AUROC: yes (+2.65 pt). H: no actionable effect (+0.44 pt, NO-GO gate). ACC: errors slightly help (−1.12 pt when corrected).**
2. Dominant mechanism FA_U or FR_S? → **Not established (stage-2 attribution not run per NO-GO).**
3. Improvements in native merged output, branch-independent probe, or both? → **Native merged output only (Readout A). Readout B: INCONCLUSIVE (no matched control by design after NO-GO).**
