# Mathematical Objective — DOCO-USAC (M2)

Notation follows `imagenet/method/doco.py` and `imagenet/method/vpt.py` exactly.
This document formalizes the objective, the controller, and the guards. All
quantities are per refine batch `t ≥ 1` (bootstrap `t = 0` uses the unmodified
DOCO warmup; see `algorithm_design.md` §0).

## 1. Fixed DOCO objects (unchanged by USAC)

- Prompt `p ∈ R^{1×K×d}`, `K = 8`, `d = 768`; the only trainable parameter.
- Prompted CLS features for a subset `W`: `z_W(p) = f_W(x_W; p) ∈ R^{|W|×d}`
  (row `i` = CLS token of sample `x_i`, `i ∈ W`, forward with prompt `p`;
  per-sample independent — ViT + LayerNorm only).
- Raw CLS features `r_i` (prompt-free forward), fixed per batch.
- Source statistics `train_info = (σ_src, μ_src)` from 300 entropy-filtered
  source samples (`doco.py:283-323`); constant across the run.

### DOCO losses (verbatim formulas, `doco.py:126-137, 380-396`)

For any non-empty subset `W`, `|W| ≥ 2`:

```
L_stat^W(p)  = || std_i z_W(p) − σ_src ||₂  +  || mean_i z_W(p) − μ_src ||₂
L_reg^W(p)   = || C(z_W(p)) − C(r_W) ||_F
L^W(p)       = L_stat^W(p) + β · L_reg^W(p),    β = 0.5 (frozen, DOCO default)
```

where `C(Z)_{ij} = cos(z_i, z_j)` is the pairwise-cosine matrix. `L_reg` is
computed against the *raw* features of the same subset (structure preservation),
exactly as DOCO does with `raw_cls_features_id`.

## 2. Membership hypotheses (label-free)

Per batch, native routing yields scores `s_i = (1 − maxcos_i)·100` and a pooled
KMeans(2) fit with centers `c_id < c_ood`, boundary `τ = (c_id + c_ood)/2`. Define

```
S = { i : s_i ≤ c_id }                              (strict)
N = { i : s_i ≤ τ }                                 (native; ≡ DOCO id_mask)
E = { i : s_i ≤ τ + β_E (c_ood − c_id) },  β_E=0.25 (expanded)
```

`S ⊆ N ⊆ E` by construction. Labels never appear.

## 3. Virtual optimizer step (actual step space)

DOCO rebuilds `AdamW([p], lr=0.1)` each batch from zero moments
(`doco.py:143, 62-63`). With `g_W = ∇_p L^W(p)` and decoupled weight decay
`wd = 0.01`, the first AdamW step (factoring out `lr`) is the closed form

```
d_W = −( g_W / (|g_W| + 10⁻⁸)  +  wd · p )        (elementwise)
```

`|·|` is elementwise absolute value. This equals the step `optimizer.step()`
would apply on subset `W` up to floating-point op order (verified in smoke,
tolerance 1e−5 relative). One shared grad-forward on `x_E` + three
subset-reduction losses + three backward passes (stash/zero between) give
`d_S, d_N, d_E`.

## 4. Sensitivity statistics

**Directional agreement** (conditioning statistic only):

```
A = min( ⟨d_S, d_N⟩ / (||d_S||·||d_N||),  ⟨d_N, d_E⟩ / (||d_N||·||d_E||) )
```

**Loss-transfer matrix** (benefit statistic): for `W, V ∈ {S, N, E}`,

```
Δ_{W→V} = L^V(p) − L^V(p + lr·d_W)
```

evaluated by no-grad forward of `x_V` under temporarily loaded prompt
`p + lr·d_W` (load/restore; live prompt non-mutation asserted in smoke).
Positive `Δ` = the step computed on `W` decreases the total loss on `V` to
first order. Primary entries used by the gate: `Δ_{N→N}`, `Δ_{N→S}`, `Δ_{N→E}`,
`Δ_{S→S}`, `Δ_{S→N}`.

## 5. Controller as a decision functional

Frozen constants: `τ_agree = 0.5`, `ε = 0`, `ρ = 0.1`, `β_E = 0.25`,
`min_H = 2`, one halving retry. The action map
`π: batch state → {NATIVE_STEP, STRICT_STEP, ABSTAIN}`:

```
if size/non-finite short-circuit (§7 of algorithm_design):
    degenerate_strict (|S| < min_H, others ≥ min_H) → NATIVE_STEP (guards only)
    sets_coincide (S = N = E)                       → NATIVE_STEP (guards only)
    nonfinite (any g/loss/Δ not finite)             → ABSTAIN
elif A ≥ τ_agree  and  Δ_{N→N} > 0  and  min(Δ_{N→S}, Δ_{N→E}) ≥ −ε:
    NATIVE_STEP
elif A < τ_agree  and  Δ_{S→S} > 0  and  Δ_{S→N} ≥ 0:
    STRICT_STEP
else:
    ABSTAIN
```

Interpretation: `A ≥ τ_agree` = membership uncertainty is *not decision-relevant*
(directions agree); the step is then taken on `N` only if it is *beneficial on
its own set* (`Δ_{N→N} > 0`) *and* non-harmful on every hypothesis
(`min(Δ_{N→S}, Δ_{N→E}) ≥ 0`). `A < τ_agree` = decision-relevant uncertainty;
only the strict core may act, and only if its step helps both itself and the
native set. Gradient agreement is never sufficient — `Δ`-terms are mandatory.

## 6. Executed update and guards

On `ACTION ∈ {NATIVE_STEP, STRICT_STEP}` with chosen set `W* ∈ {N, S}` and
candidate step `u = lr · d_{W*}`:

```
S1 (trust region):   if ||u||_F > ρ · ||p||_F:  u ← u · ρ·||p||_F / ||u||_F
S2 (source anchor):  p' = p + u
                     if L_stat^E(p') > L_stat^E(p):  u ← u/2; recompute p'; re-check once
                     if still > : ABSTAIN
p ← p'                ; EMA stats updated on prompted stats of W* (native rule)
```

Objective realized by an accepted step: a **first-order decrease of DOCO's own
alignment loss on a label-free membership hypothesis, certified non-harmful (S2)
and non-explosive (S1) under every admissible hypothesis**, or no step at all.
On `ABSTAIN`: `p` and EMA frozen; both inference branches run under `p`
(DOCO's existing no-adaptation path).

Inference is never re-routed: ID logits = `x_N` under pre-step `p`; OOD logits =
`x_~N` under post-step `p'` (unchanged `p` on abstain); merge by `N`
(separated-mask contract, `causal_update_diagnostic`).

## 7. Baseline objectives (M0, M1, M3)

**M0 — native DOCO:** `π ≡ NATIVE_STEP` always; `W* = N`; no guards; no
controller forwards. Certified caches `gateD` (gaussian) and `p2` (brightness)
are the M0 results — no rerun.

**M1 — confidence-weighted DOCO:** weight each native sample in the stat loss by
routing confidence. With `t = IQR({s_i}_{i∈N}) + 10⁻⁶` (batch-derived, frozen
rule) and `w_i = sigmoid((τ − s_i)/t)`, normalized `w̃_i = w_i / mean(w)`:

```
L_stat^{N,w}(p) = || Σ_i w̃_i z_i(p) − μ_src ||₂ + || sqrt(Σ_i w̃_i (z_i(p) − μ_w)²) − σ_src ||₂
```

with `μ_w = Σ w̃_i z_i / Σ w̃_i`; `L_reg` unchanged on `N`. One step on `N` every
batch; no controller, no abstain, no guards. (Declared overlap: sample
reweighting by confidence is standard; no novelty claimed.)

**M3 — gradient-surgery guard baseline:** with `g_S, g_N, g_E` as in §3 and
PCGrad projection `P(g, h) = g − min(0, ⟨g,h⟩/||h||²)·h`:

```
ḡ = ½·[ P(g_N, g_S) + P(g_N, g_E) ]        (if either conflict, else ḡ = g_N)
step = lr · ḡ / (|ḡ| + 10⁻⁸)                (sign-normalized; no weight-decay mixing)
```

executed every batch on `N` (no abstain), with guard S1 only. This is standard
gradient surgery over update-set gradients; included to test whether M2's
controller adds anything beyond consensus projection. (No novelty claimed.)

## 8. What is *not* claimed

- Not a guarantee: `Δ ≥ 0` is a first-order, single-batch certificate, not a
  multi-step or population guarantee.
- Not contamination removal: USAC never estimates or removes contamination; the
  estimator gate showed contamination NOT SUBSTANTIAL.
- Not gradient-noise fixing: no noise estimates, no SAM/sharpness terms.
- Falsifiability: if USAC's gate statistics never depart from native action on
  the frozen cells, or M1/M3 match M2 within the noise band, the novelty
  hypothesis in `algorithm_design.md` §6 fails and is reported as such.
