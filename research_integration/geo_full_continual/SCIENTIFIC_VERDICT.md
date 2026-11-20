# GEO-FC scientific verdict: **INCONCLUSIVE** (frozen PROTOCOL §6); engineering **PASS**

| Frozen criterion | Value | Holds? |
|---|---|---|
| macro ΔH ≥ τ = 0.545 pp | +0.43 | **no** |
| ΔH > 0 in ≥ 10/15 domains | 11/15 | yes |
| macro ΔAUROC ≥ −τ | +1.69 | yes |
| macro ΔFA_U ≤ +2.0 pp | **+3.65** | **no** |
| NOT SUPPORTED: macro ΔH ≤ 0 | +0.43 | no |
| ACC-for-AUROC trade flag (ΔACC > 0 and ΔAUROC < −τ) | ΔACC −0.40, ΔAUROC +1.69 | not raised |

**Verdict: INCONCLUSIVE.**
- GEO_K gives a small, descriptively positive H difference over the complete stream: +0.43 pp, with 11/15 domains positive. That is below the relevance bound.
- The difference comes **entirely from AUROC** (+1.69 pp, 15/15 domains). It is accompanied by:
  - lower ACC (−0.40, 10/15 domains lower);
  - higher false acceptance of unknowns (+3.65 pp FA_U, which **violates the frozen ≤ +2 pp condition**);
  - lower admission purity (−2.4 pp).
- **The advantage fades along the stream:** peak +1.15 pp after 3 domains, final +0.43.
- **Evidence status:** one stream, one seed, one trajectory per arm. This is descriptive, not replicated, and no significance is claimed.

**Supported by the data:**
- In closed loop, GEO_K changes the prompt trajectory so that the entropy-based OOD separation improves consistently.

**Contradicted by the data:**
- That GEO_K works by purifying the update set. Its selection is *less* pure than native routing on its own state in 13/15 domains.
- That the DEV advantage accumulates over a long stream.

**Still unknown:**
- Whether the AUROC gain is stable across streams and seeds, or specific to this trajectory.
- Why a less pure update set improves output-entropy separation.

## Method decision (task §9: mixed results)
**GEO_K is not adopted as the method foundation.**
- Its H gain is sub-threshold and decaying.
- It increases unknown contamination and lowers ACC.

**The exact unresolved question:** why a less known-pure, source-support-selected update set improves OOD AUROC in every domain. The candidate explanations are the prompt-trajectory effect and the entropy calibration of rejected-image outputs; this run does not separate them.

**No post-hoc tuning of GEO_K is proposed.**

## One recommendation
**Before any method development, run the identical frozen GEO-FC protocol on one more OOD stream as a pre-registered replication, with no changes.**
- The single decisive uncertainty is whether the consistent +1.7 pp AUROC effect, and the sub-threshold H gain, replicate.
- If they do not, close GEO_K.
- If they do, the next diagnostic is the open question above, still without adding modules.
- **This is not run here,** because additional OOD streams were not authorised.
