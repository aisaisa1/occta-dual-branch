# SOTA Overlap Matrix — DOCO-USAC (M2) vs named prior work

Honest overlap accounting. Where a component is standard, it is declared as
standard and carries **no novelty claim**. The candidate novelty hypothesis is
stated precisely at the end and is falsifiable.

References grounded from primary sources (checked 2026-10-19):
EATA — Niu et al., ICML 2022 (in-repo: `imagenet/method/eata_unient.py`,
`eata_come.py`); UniEnt+ — Gao et al., CVPR 2024 "Unified Entropy
Optimization for Open-Set TTA" (in-repo as EATA_UniEnt, criterion `ent_unf`);
LU-OSTTA — Rafi et al., WACV 2026; ROSETTA — Zhao et al., arXiv:2604.01589;
GALA — Sahoo et al., AAAI-25 (arXiv:2404.03784); CoCo-MT-TTA — Ye et al.,
AAAI-26; gradient surgery — PCGrad (Yu et al., ICML 2021) / CAGrad (Liu et al.,
ICLR 2022).

## 1. Side-by-side mechanism comparison

| Method | What it selects/weights | Signal used | Where it acts | Update parameter | Guard mechanism |
|---|---|---|---|---|---|
| **EATA** | samples (drop high-entropy + near-duplicate) | predictive entropy, feature similarity to already-kept samples | which samples enter entropy-min loss | model weights (BN affine) | Fisher-weighted anti-forgetting regularizer toward source weights |
| **UniEnt+** | samples (keep reliable) + unknowns (entropy-*maximized*) | unified entropy objective (`ent_unf`) over reliable/unreliable split | loss sign/weight per sample group | model weights (BN affine) | entropy-margin thresholds (e_margin, d_margin) |
| **LU-OSTTA** | knowns + *useful* unknowns (soft weights) | class-conditioned dynamic energy threshold; OT-refined pseudo-labels; prototype alignment | sample weighting + pseudo-label refinement | model weights | adaptive prototype weighting (down-weight harmful) |
| **ROSETTA** | decouples csID vs csOOD objectives | entropy-min on detected csID; angular + feature-norm losses on csOOD | loss redesign (three terms) | model weights (BN) | explicit norm/angular terms suppress csOOD logits |
| **GALA** | *layers* per sample; can skip sample | gradient alignment of each layer's update w.r.t. anchor displacement | which layers update (and whether) | model weights | skip when all layers misaligned; reset window |
| **CoCo-MT-TTA** | gradient direction across *tasks* | cross-task loss-difference consensus (Taylor analysis) | update direction (consensus gradient) | model weights | second-moment plasticity constraint (magnitude cap) |
| **Gradient surgery (PCGrad/CAGrad)** | gradient components across *tasks/objectives* | pairwise gradient cosines; projection/averaging | update direction | model weights | projection removes conflicting components |
| **M1 (ours, baseline)** | samples by confidence weight in stat loss | routing score `s_i` vs KMeans boundary | weights in `L_stat` mean/std | prompt | none |
| **M3 (ours, baseline)** | same as gradient surgery over `{g_S,g_N,g_E}` | pairwise cosines of update-set gradients | update direction | prompt | S1 trust region only |
| **M2 / USAC (ours)** | *update-set membership hypotheses* `{S,N,E}` from routing scores; chooses step-on-N / step-on-S / abstain | **cross-hypothesis loss transfer** `Δ_{W→V}` + directional agreement `A` | whether/where DOCO's own prompt loss is applied this batch | prompt | S1 trust region + S2 source-anchor non-increase (step rollback) |

## 2. Explicit overlap declarations (what is NOT novel)

1. **Confidence reweighting (M1)** is standard sample reweighting; EATA and
   LU-OSTTA both reweight/filter by confidence-family signals. No novelty
   claimed; M1 exists only as a control.
2. **Gradient-consensus baseline (M3)** *is* PCGrad-style gradient surgery,
   transplanted to update-set gradients and to prompt adaptation. No novelty
   claimed; it exists to test whether M2 beats the standard technique.
3. **S1 trust-region clip** is standard gradient-norm clipping / trust region.
   No novelty claimed.
4. **S2 source-anchor rollback** (reject a step that increases `L_stat` on `E`)
   is a loss-increase step-acceptance test; in spirit related to safeguarded
   updates and to EATA's anti-forgetting goal. The *mechanism* differs (a
   per-step acceptance test on DOCO's alignment loss vs a Fisher penalty on
   weights), but the family — "don't let the update drift from the source
   reference" — is established. Declared as an adapted safeguard, not a
   novel contribution.
5. **Gradient-alignment gating** as a general idea overlaps GALA ("stop when
   gradients are uninformative"). GALA's decision unit is layers; ours is
   update-set membership. The *family* "gate adaptation on gradient
   diagnostics" is established.
6. **Nested confidence-band subsets** of a clustering boundary are a routine
   device; constructing `S/N/E` per se is not claimed novel.

## 3. Point-by-point distinction (what M2 does that none of the seven do)

| Capability | EATA | UniEnt+ | LU-OSTTA | ROSETTA | GALA | CoCo-MT-TTA | Grad surg. | **M2** |
|---|---|---|---|---|---|---|---|---|
| Adapts a **prompt** with source-statistic alignment (not BN/weights + entropy) | no | no | no | no | no | no | no | **yes (by construction; inherits DOCO)** |
| Constructs **alternative update sets** from the *same batch* and tests step transfer *across* them | no | no | no | no | no | no | no | **yes (`Δ_{W→V}`)** |
| Explicit **abstain** action when no hypothesis-robust beneficial step exists | filter≈partial | partial | no | no | skip≈partial | no | no | **yes (full-batch abstain, prompt frozen)** |
| **Conservative fallback** to the highest-precision subset under decision-relevant disagreement | no | no | no | no | no | no | no | **yes (STRICT_STEP)** |
| Benefit measured by **actual loss decrease on held-out membership slices**, not by gradient proxies | no | no | no | no | alignment proxy | consensus proxy | proxy | **yes (`Δ` matrix is loss-space)** |
| Leaves **inference routing untouched** (update-set control only) | n/a | n/a | no (changes unknown handling) | no (changes loss) | n/a | n/a | n/a | **yes (native mask always)** |

## 4. Closest relatives and the residual claim

- **Closest: GALA.** Both gate TTA updates using gradient diagnostics and can
  skip. Residual difference: decision unit (membership hypotheses vs layers),
  signal (loss-transfer on real subsets vs gradient-alignment to an anchor),
  and the conservative-fallback action. If a reviewer says "GALA already gates
  updates," the accurate response is: yes for the *family*; the membership-
  hypothesis transfer test and fallback are the specific (unproven) claim.
- **Second: CoCo-MT-TTA / PCGrad.** Both combine gradients across sources of
  disagreement. M2 deliberately performs **no** gradient mixing — disagreement
  triggers either a fallback to a *different set's* plain step or abstention.
  M3 covers the mixing alternative head-to-head.
- **EATA/UniEnt+/LU-OSTTA/ROSETTA** all act on *which samples contribute to an
  entropy-family objective on model weights*; M2 acts on *whether DOCO's
  stat-alignment objective is applied, on which membership hypothesis, this
  batch*. Different objective family, different parameter, different control
  variable. No claim of superiority over them on their own benchmarks.

## 5. Novelty hypothesis (falsifiable, frozen before any M2 run)

> For routing-based prompt domain-compensation (DOCO), per-batch control by
> cross-hypothesis loss transfer over nested routing-score sets
> (`{S,N,E}`), with conservative fallback and abstain, improves the
> safety/benefit trade-off of the update relative to (a) always-native (M0),
> (b) confidence weighting (M1), and (c) gradient surgery (M3), under the
> frozen two-cell preliminary protocol.

Failure conditions (any ⇒ hypothesis reported failed, no relabeling):
1. M2 fails the safety gate on either cell (harmful);
2. M2 passes safety but fails the efficacy gate on gaussian (null result);
3. M2's gate departs from native action on <5% of refine batches (inert
   controller — metric movement, if any, is not attributable);
4. M1 or M3 matches M2 within the 0.5 pt noise band on all primary metrics
   (no added value over standard techniques).
