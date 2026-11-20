# GEO-T1 post-hoc admission decomposition (descriptive, CPU only, 2026-11-16)

## Inputs and definitions
- **Inputs:** existing `outputs.npz` (GEO) and P1 `samples.npz` (A0). Nothing was rerun and no labels were used by any method; labels are used here only for counting.
- **Averages:** each value is the mean over 15 domains per stream.
- **Swap-in:** images that GEO admits but its own native mask rejects (`used & ~own`).
- **Swap-out:** images in the native mask that GEO drops (`own & ~used`).
- **ΔNegEnt:** GEO minus A0, computed within the admitted set (scored with pre-update logits) and within the rejected set (scored with post-update logits). The two arms admit different images, so these deltas mix a selection effect with a state effect.

## Results

| stream | swap-in: % unknown | swap-out: % known | swap-out knowns correct under GEO % | ΔNegEnt admitted K / U | ΔNegEnt rejected K / U |
|---|---|---|---|---|---|
| places365 | 60.4 | 49.0 | 68.4 | −0.31 / −1.09 | +0.05 / −0.29 |
| textures | 62.8 | 50.8 | 67.5 | −0.30 / −1.03 | +0.15 / −0.07 |
| inaturalist | 71.7 | 59.5 | 58.0 | −0.10 / −1.27 | +0.40 / −0.02 |
| sun | 67.6 | 52.0 | 66.5 | −0.15 / −1.11 | +0.44 / +0.08 |
| ssb_hard | 54.6 | 48.4 | 73.5 | −0.35 / −0.53 | +0.08 / −0.02 |
| ninco | 62.4 | 49.8 | 68.5 | −0.36 / −0.98 | −0.00 / −0.26 |

## Reading (hypotheses only; none is causal)
1. **Swaps raise contamination.** Most images that GEO swaps in are unknown (55–72%), and about half of the images it swaps out are known. Most of those known images are classified correctly (58–74%).
   - These are confident, useful knowns, lost from the update. This is the most direct candidate for the ACC loss.
2. **The AUROC side sits in the admitted unknowns.** GEO's admitted unknowns have much lower negative entropy (−0.5 to −1.3).
   - This is mostly selection: GEO admits source-like unknowns that the prompted head is not confident on.
   - The whole-stream shift on unknowns (−0.2 to −0.49, see `results/SCORE_SHIFT_DESCRIPTIVE.csv`) is consistent with these images pushing the trajectory toward lower confidence on unknowns. That causal step is untested.
3. **SSB-Hard (near-OOD) is the exception.** It has the smallest unknown shift (−0.53) and the smallest AUROC effect.
4. **Testable decomposition.** A purely additive variant (native ∪ top-m support among the rejected) would separate effect 2 from effect 1. It is not run here; it needs its own frozen protocol and authorisation.
