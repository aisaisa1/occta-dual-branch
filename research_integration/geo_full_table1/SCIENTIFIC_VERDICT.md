# GEO-T1 scientific verdict

**Verdict:** NO SIX-STREAM H BENEFIT. The AUROC effect replicates, but ACC degrades on every stream. GEO_K as a routing replacement is **NOT ADOPTED** as the proposed-method foundation.

**Scope:**
- **Run:** one seed (RNG_SEED 1); six P1 OOD streams; 90 domains; full continual stream per OOD stream.
- **Significance:** one seed and six streams **do not establish statistical significance across independent seeds**. No significance test was pre-registered, and none was run.
- **Preserved:** the GEO-FC Places365 verdict (INCONCLUSIVE) is kept exactly as written. GEO-T1 adds evidence; it does not revise GEO-FC.

## 1. Six-stream Table 1 (`results/MASTER_TABLE1.md`)

| Method | Places | Texture | iNatur. | SUN | SSB-H. | NINCO | Avg ACC | Avg AUC | H-score | Gap vs DOCO+P1 H |
|---|---|---|---|---|---|---|---|---|---|---|
| DOCO (CVPR 2026), paper* | 61.8 / 80.6 | 61.0 / 84.6 | 61.4 / 95.7 | 61.5 / 92.2 | 61.9 / 65.9 | 61.5 / 77.4 | 61.5 | 82.7 | 70.1 | N/A |
| DOCO + P1 (local reproduction) | 65.95 / 79.92 | 65.37 / 82.50 | 65.42 / 96.40 | 65.35 / 90.55 | 65.79 / 65.78 | 65.53 / 79.55 | 65.57 | 82.45 | 72.67 | 0.00 |
| DOCO + P1 + GEO_K (local, 1 seed) | 65.55 / 81.62 | 64.68 / 83.60 | 64.82 / 96.70 | 65.25 / 91.69 | 64.74 / 65.69 | 64.96 / 80.60 | 65.00 | 83.32 | 72.64 | **−0.03** |

**How to read the table:**
- Cells are ACC / AUC.
- **H-score** is the mean of the 90 per-domain H values.
- Paper H rank and M1 ΔACC vs A1 are N/A: the definitions are inconsistent or unverified.
- \*The paper row is not directly comparable: it uses energy AUC and the original preprocessing.

## 2. Answers

| Question | Answer | Label |
|---|---|---|
| Overall Δ (GEO − DOCO + P1) | ΔAvg ACC **−0.57**, ΔAvg AUC **+0.87**, ΔH **−0.03** | M |
| Streams with H > A0 | 3/6: Places +0.43, SUN +0.33, NINCO +0.06. **Negative:** Textures −0.03, iNat −0.36, SSB-H −0.61. Domains: 46/90 (chance level) | M / G |
| Does AUROC replicate? | **Yes, in direction:** 5/6 streams and 73/90 domains. **Size:** +0.30 to +1.69; SSB-Hard is null (−0.09) | G |
| Does ACC degrade? | **Yes:** 6/6 streams negative, 30/90 domains positive | G |
| Routing | ΔFA_U +4.16, Δpurity −3.85 (six-stream mean). The selection used is less pure than GEO's own native mask in 74/90 domains | G |
| Trajectory | Mean first-7 ΔH +0.05, last-7 ΔH −0.16. The decay seen in GEO-FC recurs | G |
| Supplementary frozen GEO-FC rule, per stream | Places, SUN and NINCO INCONCLUSIVE; Textures, iNat and SSB-H CONTINUAL BENEFIT NOT SUPPORTED. No stream SUPPORTED | (diagnostic) |
| Engineering | 75/75 domains COMPLETE; all preflight checks and per-batch gates PASS | R |
| Why AUROC goes up | Descriptive only: GEO raises output entropy more on unknowns than on knowns. The causal role of the extra admitted unknowns is not established | C (not established) |

## 3. Decision: is GEO_K suitable as the proposed-method foundation?

**No, not in its current form.**

The reason is **not** the purity decrease alone. The decision rests on three results together:
1. **H:** the six-stream H gain is zero (−0.03 pp), with 46/90 domains positive.
2. **ACC:** ACC falls on all six streams.
3. **AUROC:** the AUROC gain is consistent, but in H it is cancelled by the ACC loss, and it vanishes on near-OOD (SSB-Hard).

The premise that GEO_K is a purer routing selector is also contradicted at the full-stream scale (74/90 domains less pure than its own native mask).

**What survives,** as a reproducible but descriptive phenomenon: a source-geometry admission perturbation shifts the prompt trajectory toward a better known/unknown entropy separation on far-OOD streams (5/6), at an ACC cost.

## 4. One next research decision

**Close GEO_K as a routing or admission method.** Run no tuning, seeds or variants of it.

**Carry forward only the replicated observation:** AUROC can rise while ACC falls. This means the score and the classifier are decoupled under the DOCO update.

The next step should come from an objective that targets known-class ACC under native routing, since ACC is the side GEO loses on every stream. It should **not** come from another routing selector.

The concrete next candidate must be specified and frozen separately, and needs a new authorisation.
