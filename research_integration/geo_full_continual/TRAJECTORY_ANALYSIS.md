# GEO-FC trajectory analysis (descriptive; one stream, so no significance is claimed)

## 1. Accumulation over the stream (`results/CUMULATIVE_TRAJECTORY.csv`)

| Through domain | 0 | 1 | 2 | **3** | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| running macro ΔH (pp) | 0.42 | 1.02 | **1.15** | 1.11 | 0.98 | 0.80 | 0.62 | 0.58 | 0.61 | 0.65 | 0.65 | 0.52 | 0.51 | 0.45 | **0.43** |
| pooled ΔH (pp) | 0.42 | 1.06 | 1.17 | 1.07 | 1.00 | 0.81 | 0.65 | 0.60 | 0.63 | 0.68 | 0.70 | 0.56 | 0.56 | 0.49 | 0.45 |

- **The advantage does not accumulate.** It peaks after the third domain (impulse_noise; the noise corruptions plus the first blur), then shrinks.
- **First 7 domains:** mean ΔH +0.62. **Last 7:** +0.26.
- **Late-stream reversals:** motion −0.09, zoom −0.43, contrast −0.96 and pixelate −0.32.

## 2. Is it routing or adaptation?

| Per domain (mean of 15) | A0 | GEO's *own* native routing (on GEO's state) | GEO's used set (top-K support) |
|---|---|---|---|
| admitted / domain | 4,803 | 4,999 | 4,999 (identical K by construction) |
| purity (%) | 69.03 | **≈ 69** (69.0–70.0 typical) | **66.65** |
| FA_U (%) | 29.72 | ≈ 31 | **33.37** |

1. **Prompt adaptation changes routing state.** GEO's own native routing admits about 4% more images per domain than A0 (32.0 against 30.8 per batch), with roughly native purity.
2. **GEO_K selection is less pure than native routing on the same state.**
   - In 13/15 domains, the top-K-by-support set has lower purity and higher FA_U than GEO's own native mask. Exceptions: defocus and motion.
   - Contrast is the clearest case: 56.8% purity against 69.2% for its own native mask, and the largest ΔH loss (−0.96).
   - About 7.4 of about 32 admitted images are swapped per batch.
   - Prompt-free source support therefore **does not purify admission** over a long stream. This is consistent with E0029 (support does not predict utility) and with E0028's FA_U +2.7 on VAL.
3. **Yet AUROC improves in every domain (+0.6 to +3.2), while ACC falls in most.**
   - Because selection lowers purity, the AUROC gain must come from the **different prompt trajectory**: the entropy separation of the final outputs, on known and unknown images alike.
   - Cleaner admission is not the mechanism.
   - The gain is largest early (+2.4 to +3.2 in domains 1–4) and smallest late (+0.6 to +1.0 in domains 12–14).
4. **ACC:** GEO's update set is less known-pure. Over the stream this costs known-class accuracy (−0.40 macro, −2.24 on contrast). That is the opposite direction of GEO_K's original motivation.

## 3. Relation to earlier evidence
- **E0021 (DEV, 20-step):** GEO_K +1.36. The full stream's DEV domains: +1.02. **Direction reproduced.**
- **E0028 (VAL, 20-step):** −0.49, with FA_U +2.7. The full stream's VAL domains: +0.19, with FA_U higher in all 4. **The higher false-acceptance reproduces; the H sign does not.**
- **E0033 (one-step exchange):** support-margin swaps removed unknowns. In the closed loop with full top-K selection, contamination rises instead.
