# Algorithm Design — USAC: Update-Set Agreement Control for DOCO (M2)

Status: complete specification, design only, no implementation in this task.
Originals untouched; implementation will live only under
`research_integration/proposed_doco_v1/` and reuse the certified runner patterns
from `doco_component_audit/` (instance-level patch of `DOCO.forward`, separated
`native_mask` / `update_mask`, in-run alignment assertions).

Method name: **DOCO-USAC** (Update-Set Agreement Control).

## 0. What is preserved (bitwise where marked)

| Component | Treatment |
|---|---|
| Backbone, head, `PromptViT` prompt parameterization | unchanged |
| `train_info` (source std/mean, 300 entropy-filtered source samples) | unchanged, never recomputed |
| Routing: `_compute_routing_features`, 512-score pool, KMeans(2) `_predict_id_mask` | **unchanged, always native** — inference routing is never modified |
| Native inference semantics (certified separated-mask contract): ID branch = `x[N]` under **pre-step** prompt; OOD branch = `x[~N]` under **post-step** (or unchanged-on-abstain) prompt; merge by native mask `N` | unchanged |
| Bootstrap (batch 0, no adapted prompt): 50 warmup AdamW steps on native `N`, exact `_bootstrap_new_prompt` path | **unchanged; controller never acts on bootstrap** |
| Refine cadence: 1 optimizer step per batch, fresh AdamW(`lr=0.1`, default betas/eps, decoupled `wd=0.01`) rebuilt per batch (`doco.py:143`) | unchanged for accepted steps |
| Losses: `L_stat` (prompted mean/std L2 vs `train_info`) + `0.5·L_reg` (prompted vs raw pairwise-cosine Frobenius) | unchanged formulas; evaluated on controller-chosen subsets |
| EMA prompt stats `α=0.999`, score pool extension, loader/RNG order | unchanged; on **abstain** batches EMA and prompt are frozen (no update) |

## 1. Three membership hypotheses (no labels)

Per refine batch, after native routing produces scores `s_i = (1 − maxcos_i)·100`
and the pooled KMeans fit with centers `c_id < c_ood` (boundary `τ = (c_id+c_ood)/2`):

- **Strict `S = {i : s_i ≤ c_id}`** — native samples at least as typical as the ID
  centroid. Highest-expected-purity hypothesis. Parameter-free cut at the centroid.
- **Native `N = {i : s_i ≤ τ}`** — exactly DOCO's mask (1-D 2-means predict ≡
  midpoint rule; bitwise identical to `_predict_id_mask` output).
- **Expanded `E = {i : s_i ≤ τ + β(c_ood − c_id)}`, β = 0.25 (frozen)** — native
  plus the inner half of the OOD-side cluster (the just-above-boundary band).
  Highest-expected-recall hypothesis.

Nested: `S ⊆ N ⊆ E`. All cuts come from the same existing KMeans fit; zero new
tunable parameters (β's semantic: half-width of the OOD-side inter-centroid
interval). Labels never enter.

## 2. Update-sensitivity measures (per refine batch)

At refine time the live prompt is the EMA'd saved prompt `p` (loaded as in
`doco.py:141`). For each hypothesis `W ∈ {S, N, E}` with `|W| ≥ 2`:

1. **Virtual step direction (actual optimizer-step space).** DOCO rebuilds a fresh
   AdamW each batch ⇒ the first step from zero moments is closed-form:
   `d_W = −( g_W/(|g_W| + 1e−8) + wd·p )` (elementwise; `lr` factored out),
   where `g_W = ∇_p [ L_stat^W(p) + 0.5·L_reg^W(p) ]` with raw features of `W`
   for `L_reg`. One grad-forward on `x_E` (superset; ViT/LayerNorm ⇒ per-sample
   independent features) + three subset-reduction losses + three backward passes
   (stash/zero between). This `d_W` is numerically identical (≈1e−7) to the step
   `optimizer.step()` would take on `W`; smoke verifies this equivalence.
2. **Directional agreement:** `A = min( cos(d_S,d_N), cos(d_N,d_E) )` (worst-case
   native-vs-neighbor agreement in actual step space). Secondary telemetry:
   raw-gradient cosines.
3. **Loss-transfer matrix (the benefit test, not a gradient proxy):**
   `Δ_{W→V} = L_V(p) − L_V(p + d_W)`, evaluated by no-grad forward of `x_V` under
   temporarily loaded prompt `p + d_W` (load/restore pattern; live prompt
   non-mutation asserted). Primary entries: `Δ_{N→N}`, `Δ_{N→S}`, `Δ_{N→E}`,
   `Δ_{S→S}`, `Δ_{S→N}`. Positive = the step computed on `W` reduces the total
   loss on `V`.

**Design rule (requirement 4):** low gradient disagreement (`A` large) is *never*
sufficient to adapt. The gate additionally requires positive loss transfer
(`Δ` terms). Agreement is a conditioning statistic; benefit is measured by actual
first-order loss decrease on held-out membership slices.

## 3. Decision rule (fully specified)

Frozen constants: `τ_agree = 0.5`, `ε = 0`, `ρ = 0.1`, `β = 0.25`,
one halving allowed. Degenerate sizes use `min_H = 2`.

```
REFINE-BATCH CONTROLLER (batch t ≥ 1, after routing, |N| > min_samples_for_adapt):
  build S, N, E from scores (Section 1)
  # --- degenerate short-circuits (Section 5) ---
  if any of |S|,|N|,|E| < min_H or non-finite g/loss → handle per Section 5
  compute d_S, d_N, d_E; A; Δ matrix (Section 2)

  # --- gate ---
  if A ≥ τ_agree and Δ_{N→N} > 0 and min(Δ_{N→S}, Δ_{N→E}) ≥ −ε:
      ACTION = NATIVE_STEP          # membership-robust native update
  elif A < τ_agree and |S| ≥ min_H and Δ_{S→S} > 0 and Δ_{S→N} ≥ 0:
      ACTION = STRICT_STEP          # hypotheses disagree → act only on the core
  else:
      ACTION = ABSTAIN              # no hypothesis-robust beneficial step exists

  # --- execute ---
  if ACTION == ABSTAIN:
      prompt p unchanged; EMA stats unchanged; pool still extends
      ID logits = forward(x[N]) under p; OOD logits = forward(x[~N]) under p
      (identical to DOCO's existing no-adaptation path semantics)
  else:
      W* = N or S per ACTION
      p_pre = p;  d = d_N or d_S;  step = d            # lr factored out (lr=0.1)
      # guard S1 (trust region): if ||step·lr||_F > ρ·||p||_F: clip to equality
      # guard S2 (source anchor): candidate p' = p_pre + step·lr;
      #   if L_stat^E(p') > L_stat^E(p_pre): step ← step/2; re-check once;
      #   still violating → ACTION = ABSTAIN (log); else execute clipped step
      p' = p_pre + step·lr
      install p' ; EMA-update on prompted stats of W* (native _update_prompt_stats)
      ID logits = forward(x[N]) under p_pre    # pre-step timing, native semantics
      OOD logits = forward(x[~N]) under p'     # post-step, native semantics
      merge by native mask N                    # routing untouched
```

Rationale for the three actions: (i) NATIVE_STEP when the native direction is
membership-robust and beneficial; (ii) STRICT_STEP when membership uncertainty is
*decision-relevant* (hypotheses disagree) — move only what the highest-precision
core supports (the estimator gate showed selection, not contamination, is the
measurable discrepancy, so shrinking toward precision is the conservative
direction under uncertainty); (iii) ABSTAIN when even the best hypothesis's step
fails its own or cross-hypothesis benefit test — DOCO already has this path for
degenerate batches; we extend it to genuinely no-benefit batches.

## 4. Safeguard against semantic distortion / harmful movement

- **S1 trust region:** per-step relative cap `||Δp||_F ≤ ρ·||p||_F`, ρ = 0.1.
  A priori justification: certified traces show typical refine `||Δp||₂ ≈ 80.6`
  with `||p||₂ ≈ 1.1e4` ⇒ typical relative step ≈ 0.007; ρ = 0.1 is >10× typical
  and binds only pathological steps. Deterministic clip; logged.
- **S2 source anchor:** the accepted step must not increase `L_stat` evaluated on
  the most inclusive hypothesis `E` (one halving retry, then abstain). `train_info`
  is DOCO's own semantic reference; non-increase of source-statistics
  misalignment under *every* membership hypothesis (E ⊇ S, N) is the label-free,
  test-time-only definition of "no unnecessary semantic distortion."
- Both guards use only permitted test-time information (current batch features,
  current prompt, `train_info`). Neither uses labels, future batches, or
  evaluation metrics.

## 5. Uncertain / empty / degenerate subsets (complete enumeration)

| Condition | Handling |
|---|---|
| `|N| ≤ min_samples_for_adapt` (=1) | native no-adaptation branch (`doco.py:248-262`); controller inert |
| `|S| < 2` (strict too small for `L_reg`/stat geometry) | log `degenerate_strict`; **NATIVE_STEP path with guards only** (no hypothesis test — no conservative alternative exists) |
| `E == N` (empty boundary band) | log `no_boundary_band`; E-conditions reduce to N-conditions (vacuous); gate uses `A = cos(d_S,d_N)` and `Δ_{N→S}` only |
| `S == N == E` (sets coincide) | log `sets_coincide`; controller inert → NATIVE_STEP with guards |
| `2 ≤ |N| < 2` impossible; `|N| ≥ 2` but `|E| < 2` implies `|N| < 2` (contradiction) | — |
| NaN/Inf in any `g_W`, loss, or `Δ` | log `nonfinite`; **ABSTAIN** this batch |
| Bootstrap batch (no adapted prompt) | native 50-step bootstrap, exactly `doco.py:170-203`; no controller |
| Empty batch `x` | cannot occur (drop_last=True); explicit no-op if hit |

Every short-circuit is logged in per-batch telemetry (`action`, `reason`).

## 6. Distinctness from prior work (summary; full matrix in `sota_overlap_matrix.md`)

- vs **EATA / UniEnt+**: they filter/weight *samples* by entropy within one loss
  and adapt BN/weights; USAC constructs *alternative update sets* from routing
  scores and gates the *execution* of DOCO's own prompt objective via
  cross-set loss transfer. No entropy, no Fisher, no pseudo-labels.
- vs **LU-OSTTA**: it *uses* unknowns via energy thresholds + OT pseudo-label
  refinement + prototype weighting; USAC never pseudo-labels and never routes
  unknowns into the ID branch — only into (or out of) the *update* set, with
  inference routing untouched.
- vs **ROSETTA**: they redesign the loss to decouple ID/OOD objectives; USAC
  keeps DOCO's loss verbatim and decides *whether/where* to apply it.
- vs **GALA**: same family of "gradient-alignment to gate adaptation," but
  GALA's unit of decision is *layers per sample* with an anchor-displacement
  alignment; USAC's unit is *update-set membership hypotheses* with
  cross-set loss-transfer benefit tests and an explicit abstain action.
  Declared overlap: both skip updates when gradients are uninformative.
- vs **CoCo-MT-TTA**: they reach consensus across *task* gradients (different
  losses) with a plasticity constraint; USAC measures agreement across
  *membership hypotheses of the same loss* and gates by loss transfer, not by
  consensus of the step itself (no gradient surgery is performed in M2).
- vs **standard gradient surgery (PCGrad/CAGrad)**: M2 performs **no projection
  or gradient mixing**; M3 is exactly that family and is included as a baseline,
  not as a novelty claim.

**Novelty hypothesis (falsifiable):** the cross-hypothesis loss-transfer gate +
conservative-fallback + abstain triplet, applied to routing-constructed update
sets of a prompt-based domain-compensation objective, improves the
reliability/benefit trade-off over (a) always-native (M0), (b) confidence
weighting (M1), and (c) gradient surgery (M3). If USAC's gate never departs from
native action, or M1/M3 match it, the hypothesis **fails** and will be reported
as such.

## 7. Cost accounting

Per refine batch (native baseline ≈ 1 routing fwd + 1 adapt fwd/bwd + 1 OOD fwd):

| Item | Added by USAC |
|---|---|
| Backward passes | +2 (three subset losses on one shared grad-forward; native does 1) |
| Forward passes | +1 grad-forward on `x_E` (native: on `x_N`) + up to 5 no-grad subset forwards for the Δ matrix (each on ≤64 samples) + 1 no-grad forward under `p'` for `L_stat^E` guard + ID/OOD forwards (unchanged count) |
| Virtual optimizer state | none (closed-form first step; no optimizer object beyond the fresh AdamW DOCO already builds) |
| Memory | +2 prompt-sized grad buffers (8×768 floats each — negligible); no parameter or feature-cache growth (subsets share the `x_E` forward) |
| Optimizer/EMA state behavior | identical semantics on accepted steps; frozen on abstain |
| Bootstrap | unchanged (50 native steps; no controller) |
| Estimated wall time | ≤ 2× native full stream (refine batches ~1.8–2.2×; bootstrap unchanged); to be measured in implementation, not asserted |

M1 adds one weighted reduction (no extra forwards). M3 adds +1 grad-forward and
+1 backward (g_S, g_E) plus projection arithmetic (elementwise, free).
