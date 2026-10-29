# Problem Formulation — DOCO Update-Set-Aware Control (Q1, V1)

## 1. Research question

Can DOCO's domain-compensation updates be made more reliable under **uncertainty in
adaptation-set membership**, without target labels and without changing DOCO's native
inference routing?

"Reliable" is defined operationally: the per-batch prompt update should not depend
materially on which *plausible* membership hypothesis happens to be used, and should
not be executed when it would fail to transfer even within the observable data.

## 2. Evidence base (completed, certified — recap only)

| Finding | Source | Numbers |
|---|---|---|
| Update-set composition has a causal effect on update quality | `causal_update_diagnostic/` (UORACLE vs CONTROL replay, matched protocol, verdict SUPPORTS_ADAPTATION_HARM) | merged ΔAUROC-energy **+2.53 pt**, ΔH-energy +0.45 pt, ΔACC −1.02 pt; fixed-probe final-position ΔH-energy **+1.68 pt**, ΔAUROC-energy +2.82 pt |
| Native membership is materially uncertain | gateD/p2 certified caches, estimator gate | purity 69.95 % / 75.42 %; FR_S 38.74 % / 23.30 %; FA_U 26.32 % / 25.00 %; routing AUROC ≈ 0.725–0.740 |
| Selection discrepancy among true-known is MEASURABLE (marginal), contamination is NOT SUBSTANTIAL | `estimator_gate/estimator_gate_report.md` | selection 5.06 (81 % of batches > sampling null p95); contamination 3.84 (0.6 % > null p95) |
| Contamination-only harm and gradient instability are **NOT** independently established | same + causal report | downstream harm was INCONCLUSIVE pre-diagnostic; the diagnostic tested composition as a whole, not its two components |

**Consequences for method design (mandatory):**

1. The method must target **membership uncertainty as a whole** (selection + contamination
   jointly), not "contamination removal" (not established as the harm channel) and not
   "gradient-noise fixing" (not established).
2. The oracle upper bound is modest on merged outputs (ΔH +0.45) and larger on the
   branch-independent probe (ΔH +1.68). Any success bar for a label-free controller must
   sit **inside this envelope** — a label-free method is not expected to reach the oracle.
3. The oracle showed the counterfactual is not uniformly better (ACC −1.02). The method
   must therefore be allowed to **abstain** (skip an update) rather than always stepping.

## 3. Formal problem statement

Per test batch `t`, DOCO observes routing scores `s_i = (1 − maxcos_i)·100` for each
sample (doco.py:75–113), fits 2-means on a 512-score pool, and admits a native set
`N_t` (low-score cluster). The prompt `p` is refined by one AdamW step minimizing
DOCO's alignment loss `L_stat + β·L_reg` on `N_t` (doco.py:139–168, 380–404).

The **true shifted-known set** `A_t* = {i : label_i ∈ [0,999]}` is unobservable at test
time. `N_t` is one noisy realization of `A_t*` (purity ≈ 0.70, recall ≈ 0.61–0.77).
The causal diagnostic established that swapping `N_t` for `A_t*` in the update changes
outcomes materially ⇒ the update map `(p, N_t) → p'` is **sensitive to membership**.

Design goal: a label-free controller that, per batch, either (a) executes DOCO's own
update step on a *chosen admissible set*, (b) executes a more conservative variant, or
(c) abstains — using only observable test-time information (routing scores, prompted
and raw features, source statistics `train_info`, the current prompt).

## 4. Scope and constraints (all binding)

- **Preserved exactly:** backbone, classifier head, prompt parameterization and
  lifecycle (bootstrap 50 steps on batch 0, refine 1 step/batch), `train_info`,
  score pool + KMeans native mask, native inference routing (ID = `x[N]` under
  pre-step prompt, OOD = `x[~N]` under post-step prompt, merge by native mask —
  the certified separated-mask semantics), optimizer type (fresh AdamW per batch,
  lr 0.1, default betas/eps/wd), EMA `α = 0.999`, `β_reg = 0.5`, loader/RNG order.
- **No target labels** anywhere in selection, control, or losses. Oracle labels were
  used only by the diagnostic; they must not appear in this method.
- **No changes to `imagenet/` originals.** New code lives only under
  `research_integration/proposed_doco_v1/`, reusing the certified runner patterns from
  `doco_component_audit/`.
- **No hyperparameter tuning.** All controller constants are frozen in this document
  set with a priori justification; the preliminary evaluation is not a sweep.
- **Honesty requirement:** where the design reduces to an established technique, this
  is declared in `sota_overlap_matrix.md`; no novelty is claimed for M1 or M3.

## 5. Deliverable of this task

A fully specified candidate method (M2 = DOCO + Update-Set Agreement Controller,
"USAC"), its baselines (M0/M1/M3), implementation contract, and a frozen preliminary
evaluation protocol for gaussian_noise sev5 and brightness sev5. **No implementation
and no GPU runs in this task.**
