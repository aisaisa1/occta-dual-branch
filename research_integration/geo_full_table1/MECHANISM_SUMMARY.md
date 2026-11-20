# GEO-T1 mechanism summary (descriptive; one seed)

## Sources and labels
**Sources:**
- `results/STREAM_DELTA_TABLE.csv`
- `results/CONTINUAL_TRAJECTORY.csv`
- `results/SCORE_SHIFT_DESCRIPTIVE.csv` (post-hoc and CPU-only)

**Definitions and units:**
- All values are pp unless stated, as means of 15 per-domain values.
- "own" is the native DOCO routing mask that GEO computes on its own state (the source of K_t). "used" is the GEO top-K_t mask that adaptation actually used.

**Claim labels:**
- [M] metric improvement
- [R] reliability
- [C] causal explanation (not established by this design)
- [G] generalisation evidence

## 1. Routing: FA_U and purity of the selection used for adaptation

| stream | A0 FA_U | GEO FA_U | ΔFA_U | A0 purity | GEO purity | Δpurity | GEO-own purity | domains with used purity < own |
|---|---|---|---|---|---|---|---|---|
| places365 | 29.72 | 33.37 | +3.65 | 69.03 | 66.65 | −2.38 | 69.04 | 13/15 |
| textures | 27.35 | 31.73 | +4.38 | 71.04 | 66.91 | −4.13 | 71.23 | 10/15 |
| inaturalist | 15.78 | 22.78 | +7.01 | 82.90 | 75.93 | −6.97 | 84.06 | 14/15 |
| sun | 29.97 | 33.76 | +3.80 | 70.42 | 66.06 | −4.36 | 71.18 | 13/15 |
| ssb_hard | 44.27 | 45.49 | +1.21 | 58.03 | 56.99 | −1.05 | 57.88 | 10/15 |
| ninco | 28.18 | 33.09 | +4.91 | 70.04 | 65.82 | −4.22 | 69.51 | 14/15 |
| **six-stream mean** | | | **+4.16** | | | **−3.85** | | **74/90** |

**What the routing table shows:**
- **[G] Admission:** on every stream, GEO_K admits more unknowns than native DOCO routing, and its admitted set is less pure.
- **Paired comparison:** GEO's own native mask, computed on the same state with the same K_t, is purer than the GEO selection in 74/90 domains. GEO's own mask is also about as pure as A0's.
- **Conclusion:** the source-support kNN score therefore **does not purify routing** at the full-stream scale. The loss of purity is largest where native routing is already easiest (iNaturalist, −6.97).
- **Per-batch gates:** swaps per batch were 7.0–7.8 of about 31 admitted images, and every gate held in every batch (|used| = own K_t, routing once, FIFO once).

## 2. Score separation: where the AUROC change comes from (post-hoc, descriptive)

The values below are mean negative entropy (higher means more confident). Δ is GEO minus A0.

| stream | Δ known | Δ unknown | AUROC Δ |
|---|---|---|---|
| places365 | −0.177 | −0.490 | +1.69 |
| textures | −0.194 | −0.298 | +1.10 |
| inaturalist | −0.067 | −0.197 | +0.30 |
| sun | −0.070 | −0.253 | +1.14 |
| ssb_hard | −0.195 | −0.227 | −0.09 |
| ninco | −0.261 | −0.419 | +1.05 |

**What the score table shows:**
- **[G] Entropy shift:** GEO's prompt trajectory raises output entropy on all six streams, and raises it more for unknowns than for knowns. The AUROC gain tracks the size of this gap.
- **SSB-Hard is the exception:** it is near-semantic OOD, the gap is smallest (0.03), and AUROC does not improve.
- **[C] Not established:** that this happens *because* more unknowns are admitted into the update. That is consistent with the result, but the design does not test it.

## 3. Known-class accuracy
- **Churn:** about 4.2–4.9 pp of A0-correct known images become wrong under GEO, while 3.8–4.2 pp move the other way.
- **[G] Net ACC:** −0.10 to −1.05 per stream, **negative on all 6 streams** (30/90 domains positive).

## 4. Trajectory

| stream | first-7 ΔH | last-7 ΔH |
|---|---|---|
| places365 | +0.62 | +0.26 |
| textures | +0.23 | −0.22 |
| inaturalist | −0.58 | −0.28 |
| sun | +0.41 | +0.29 |
| ssb_hard | −0.56 | −0.78 |
| ninco | +0.20 | −0.21 |
| **mean** | **+0.05** | **−0.16** |

- **[G] Decay:** the advantage decays over the stream on 4/6 streams, replicating the GEO-FC decay pattern.
- **Prompt norm:** the final prompt norm was 178.8–183.9 on every stream (no divergence).

## 5. Cost
- **Runtime:** GEO took 3,902–3,967 s per stream, about the same as A0's runtime.
- **VRAM:** peak reserved was ≤ 7.25 GiB on the new streams.
- **[R] Engineering:** 75/75 domains COMPLETE, with all per-batch gates passing.
