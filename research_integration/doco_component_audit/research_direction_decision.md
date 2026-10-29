# Research Direction Decision — Which DOCO Component to Improve First

## 1. Recommendation

**Improve the ID/OOD admission component first — the score → `id_mask` path
(`imagenet/method/doco.py:75-113`: routing features, prototype-distance score, 512-score
pool, hard KMeans split) — subject to the pre-registered gate in
`decisive_diagnostic_plan.md`.**

This is the one component where (a) a concrete, quantified failure exists at the
algorithm's own operating point, (b) the paper provides no quality measurement whatsoever
(only module on/off), (c) the component is mechanically upstream of every other DOCO
component, and (d) a decisive, bounded test exists. The recommendation is *conditional by
design*: if the oracle gate fails, this document's fallback (§7) applies and no
implementation starts.

**The single limitation in one sentence:** DOCO's sample splitting is evaluated by
removal, never by quality — and at its native operating point it builds the domain-
compensation target on an adaptation set that is only ~70-75% shifted-known and excludes
~23-39% of shifted-known, at a routing-signal ceiling of AUROC ≈ 0.73 (two full cells +
smoke replication, recomputed from existing caches) — while its actual cost to
ACC/AUROC/H remains unproven, which is exactly what the bounded diagnostic measures.

## 2. Why this component (evidence recap)

| Criterion | Supporting fact (source) |
|---|---|
| Failure exists | Purity 69.95% / 75.42%; FA_U 26.32% / 25.00%; FR_S 38.74% / 23.30% (gateD/p2 caches ↺; smoke 68.24/28.91/37.89) |
| Signal-limited | Routing AUROC 0.7251 (3/156 batches < 0.6); prior Gate D 0.727; best tested score on the cell is entropy 0.740 (`gate_d_ananc_diagnostics.md`) |
| Upstream of all else | App. A.2 "estimate δ_t using only likely ID"; `L_stat` on admitted set only (`doco.py:385-388`); excluded S inferred with a prompt they did not train (`doco.py:264`); routing itself becomes prompt-conditioned after batch 1 (`doco.py:79-84`) |
| Answered by nobody | Paper Table 4 toggles S on/off (single runs, no variance); no purity/FR_S/FA_U/calibration/oracle anywhere in the paper (full-text verified) |
| Cheap decisive test | Oracle-mask arms ≈ 6 min/run, ≤ 4 runs, controls pre-existing (`decisive_diagnostic_plan.md`) |
| Alternatives weaker | Every other axis is ALREADY-ABLATED (scores, κ, severity, β×L, batch size, order, modules, compute) or HYPOTHESIS/NEEDS-EVIDENCE with costly tests (lifecycle quirks, transitions) — `bottleneck_ranking.md` |

## 3. Exact scope of "improve"

In scope: how routing scores are produced, pooled, and cut into the adaptation mask —
i.e. the module the paper calls Sample Splitting (S), at `doco.py:75-113` plus its
callers in `forward` (`doco.py:236-281`). Out of scope (held fixed): alignment and
regularizer losses, prompt lifecycle/EMA, propagation timing, evaluation scores,
protocol/hyperparameters. The deliverable of a future improvement would be a *label-free
admission rule* that beats the native split's downstream outcomes under the identical
protocol — never a threshold fitted on test labels.

## 4. Simplest existing baselines that must be beaten first

An improvement is only meaningful if it beats these cheap, established controls
(each run on the same cells/protocol, no novelty claimed for any of them):

- **B0 — source-referenced fixed threshold.** Calibrate one cut on the proto score using
  only the 300 source samples already collected for `train_info` (`doco.py:283-323`);
  no target data at all. Tests whether the pooled-KMeans adaptivity adds anything.
- **B1 — score swap to entropy.** The best tested S/U score on this cell (0.740 vs the
  router's 0.727). Established score, trivial change, pure control.
- **B2 — EATA-style reliability filter** as the admission rule (established TTA
  sample-selection machinery).
- **B3 — clustering-variant swap** (GMM/Otsu on the same score) — listed only to be
  explicitly excluded as a contribution (see §5).

If B0-B2 already recover the oracle gap, the honest conclusion is "the native router's
adaptive machinery is unnecessary", which is still a publishable-quality *finding about
DOCO*, but not a method contribution.

## 5. What does NOT count as a methodological contribution here

Explicitly ruled out (task constraints + this repo's own prior conclusions in
`method_decision.md` / `method_novelty_mapping.md`):

- tuning thresholds, σ-scaling (`×100`), pool size, κ, or any hyperparameter;
- swapping KMeans for GMM/Otsu/k-means++ or changing seeds/n_init;
- swapping the routing score (entropy/energy/MLS/MSP) or mixing more score features
  (prior verdict: "rather than adding more score features");
- adding a second gate, an extra branch, or another module toggle;
- re-running or extending the paper's ablations (Table 4, C.2-C.4, Fig. 7);
- any conclusion drawn from test-label-tuned operating points.

## 6. Directions that *could* qualify (candidates only — no novelty is claimed here)

Each must pass (i) a literature check and (ii) the pre-registered validation used by this
repo (`method_decision.md`: no test-label tuning; class-conditional reliability and domain
shift addressed explicitly) before anyone writes "novel" anywhere:

1. **Contamination-aware estimation:** make admission and estimation jointly principled —
   replace the plain L2 mean/std matching (`doco.py:385-388`) with a breakdown-bounded or
   routing-posterior-weighted estimation of the source-statistics target, given the
   measured ~25-30% unknown contamination of the adaptation set (F3). A guarantee on how
   much unknown contamination the alignment can tolerate would be the substantive content,
   not the weight-trick itself.
2. **Uncertainty-propagated admission:** replace the hard 2-cluster cut with a calibrated
   admission score carrying a source-only error guarantee (e.g. conformal-style control on
   source-referenced scores), addressing both FA_U (precision) and FR_S (recall) at a
   stated operating guarantee — noting `method_novelty_mapping.md` already records that
   ordinary conformal validity is *not* established in this setting, so the guarantee
   itself is the research content.
3. **Stationary-reference routing:** break the adaptation-conditioned feedback loop
   (`doco.py:79-84` + 512-pool, F5) with a drift-monitored or two-timescale reference —
   *only if* bottleneck #3 first obtains cross-transition evidence (currently
   NEEDS-EVIDENCE).

Directions 1-2 are downstream of the diagnostic: without a GO verdict there is no
demonstrated loss to recover, and both are moot.

## 7. Minimum evidence required before implementing (hard gate)

From `decisive_diagnostic_plan.md` §8, implementation starts only with all of:

1. **GO:** `ΔH(A1−A0) ≥ +2.0` on the gaussian cell (oracle vs native), and
2. **Confirmation:** `ΔH(A1′−A0′) ≥ +1.0` on the brightness cell, and
3. **Channel attribution** recorded (A2a = exclusion channel, A2b = contamination channel),
   which scopes whether the work targets admission recall or precision, and
4. during implementation, beating **B0** (and reporting B1/B2) on the same two cells with
   zero test-label tuning.

If the gate returns NO-GO or AMBIGUOUS/CELL-SPECIFIC: **no implementation.** The audit's
record then stands as: split errors are demonstrable and measured for the first time, but
not causally binding under the native protocol on tested cells; attention moves to
bottleneck #3 (transition traces), which requires its own approval-gated evidence.

## 8. Relationship to the U→K (OFCL–VLM) pathway

- The recommended work is **entirely within DOCO's native S/U protocol**; it uses no
  class-incremental machinery, no A/B/C expansion, no OFCL/AnaNC retraining, and no VLM
  inference.
- **Completion of the OFCL–VLM U→K pathway is not a prerequisite** for this direction at
  any stage (diagnostic, implementation, or evaluation).
- Conversely, this direction is **not a prerequisite for U→K** — it does not block or gate
  that track.
- Where it could *later* help (a reuse, not a promise): a label-free admission rule with a
  stated false-admission guarantee is exactly the kind of gate that could control which
  unknowns are eligible as candidate support for verified U→K, with the verification step
  remaining in the external OFCL–VLM pathway. That reuse is conditional on both tracks
  succeeding independently.

## 9. Compliance record (this audit)

Documentation-only: no DOCO runs, no retraining, no VLM inference, no parameter sweeps,
no A/B/C expansion, no changes to original DOCO files (the only executions were read-only
post-hoc recomputations of metrics from existing caches, with definitions in
`component_mechanisms.md` §0.1). All failure statements are labeled
DEMONSTRATED / HYPOTHESIS / NEEDS-EVIDENCE / ALREADY-ABLATED; hypothetical failures are
never presented as established; no novelty claim is made anywhere in this audit.
