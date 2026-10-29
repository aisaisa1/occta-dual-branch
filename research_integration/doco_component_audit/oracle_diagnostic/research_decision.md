# Research decision — oracle-routing causal diagnostic

Date: 2026-10-18. Evidence: `causal_analysis.md`, `oracle_results.csv`, `analysis_raw.json`, `protocol_freeze.json`.

## Verdict (pre-registered criteria)

**STAGE-1 NO-GO.** ΔH-energy(A1 − A0) = **+0.44 pt** on gaussian_noise sev5 (gate: NO-GO if ≤ +1.0 pt; noise band ±0.5 pt). The GO-overall criteria were not reached and, per the frozen stopping rules, brightness/A2a/A2b were not authorized. Budget used: 1 of 4 oracle runs, 0 of 1 replay — compliant.

## Decision

**Stop the routing/selection-repair research line for DOCO's H-score goal.** The causal test that was pre-registered as decisive — and that grants the hypothesis its best possible case via a per-batch oracle mask — fails to deliver a practically meaningful H-score gain. Any deployable selector is bounded above by this oracle and therefore cannot be expected to clear the +1.0/+2.0 pt bars that the diagnostic plan required.

Concretely:

1. **Do not** pursue a better ID/OOD router, threshold calibration, or score redesign *as the primary bottleneck repair* under the audit's ranking. The oracle upper bound (+0.44 pt H, inside noise) closes that hypothesis on this cell.
2. **Reinterpret the audit.** The failure-evidence matrix documented selection impurity (purity ≈ 70–75%, FA_U ≈ 25–26%, FR_S ≈ 23–39%) as mechanism, but impurity ≠ recoverable loss. The ACC sign (−1.12 pt under perfect selection) shows part of the native split's "error" is load-bearing: excluding hard shifted-knowns functions as an implicit sample filter for the refine loss. Selection repair must be demoted in the bottleneck ranking below threshold-score and other candidates, and the hard-sample-selection interpretation promoted from secondary to primary.
3. **Preserve the one real signal.** Energy-AUROC improves +2.65 pt under the oracle mask, with no H-score translation because the ACC cost cancels the detection gain in the harmonic mean. This is a detection-specific, not open-set-general, effect and falls short of the pre-registered GO bar (needed ΔAUC ≥ +1.0 *alongside* ΔH ≥ +2.0). It is recorded as an observation, not a direction to pursue within this protocol; pursuing AUROC-only gains would be a new, separately pre-registered question with its own baselines (e.g. compare against simply enlarging the OOD pool or entropy-threshold sweeps), and is explicitly out of scope here.
4. **No FA_U-vs-FR_S attribution is claimed.** The A2a/A2b split was gated behind stage-1 continuation; the observed AUROC-up/ACC-down pattern is hypothesis-generating only.

## What this does not mean

- Not a claim that DOCO's routing is "fine": its AUROC is causally depressed by the native split (+2.65 pt recoverable at oracle). It is a claim that the recovery does not convert to the project's primary metric (H) and is therefore not the bottleneck to attack next.
- Not a seed/cell-general statement: one cell, one seed, thresholds frozen as practical criteria.
- Not a new method: no selector, tuning, or training was performed or licensed by this result.

## Follow-up posture (no work performed)

Per `../research_direction_decision.md`'s fallback logic: with the routing branch closed at NO-GO, the next diagnostic target is whichever candidate the audit ranked immediately below selection repair (threshold-score / calibration interactions), to be opened only as a new frozen protocol. This diagnostic is complete and stops here.

## Compliance statement

Originals under `imagenet/` unmodified (SHA-256 identical before/after; verified post-run). New code confined to `oracle_diagnostic/`. Labels used only in the oracle mask. No extra seeds, cells, corruptions, tuning, or exploratory runs. Stage-1 NO-GO stop honored exactly (no A2a, A2b, A1p, or native replay).
