# E0 hierarchy diagnosis (P1 caches, oracle labels only)

- 90 domains, seed 1, ImageNet-C severity 5; thresholds from all cached wrong-known occurrences: G1 <= 5, G2 6..9, G3 > 9. G0 is correct; G4 is unknown without a true hierarchy parent.
- Score: native post-forward negative entropy; native cosine OOD routing score and per-sample feature distance are absent. P1 target/source normalization is held fixed.
- Error groups are descriptive oracle labels, never used for adaptation in this phase. Repeated image identities across streams/corruptions preclude treating rows as independent replicates.

| Corruption | Known ACC, macro stream | Error G1/G2/G3 counts | G1 MSP | G3 MSP | G1/G3 admission |
|---|---:|---|---:|---:|---:|
| gaussian_noise | 0.6194 | 3919/3884/3597 | 0.434 | 0.328 | 0.489/0.198 |
| shot_noise | 0.6396 | 3855/3696/3243 | 0.450 | 0.354 | 0.506/0.231 |
| impulse_noise | 0.6424 | 3821/3610/3279 | 0.442 | 0.340 | 0.494/0.241 |
| defocus_blur | 0.5570 | 4129/4750/4389 | 0.401 | 0.294 | 0.532/0.276 |
| glass_blur | 0.5478 | 4210/4731/4604 | 0.419 | 0.302 | 0.540/0.265 |
| motion_blur | 0.5870 | 3977/4413/3979 | 0.429 | 0.312 | 0.541/0.268 |
| zoom_blur | 0.5897 | 4026/4397/3867 | 0.425 | 0.304 | 0.547/0.270 |
| snow | 0.6784 | 3612/3360/2661 | 0.467 | 0.331 | 0.579/0.281 |
| frost | 0.7020 | 3444/3026/2455 | 0.469 | 0.348 | 0.536/0.261 |
| fog | 0.7318 | 3194/2684/2154 | 0.484 | 0.365 | 0.598/0.303 |
| brightness | 0.8022 | 2816/1780/1328 | 0.550 | 0.452 | 0.665/0.352 |
| contrast | 0.6702 | 3720/3378/2779 | 0.447 | 0.343 | 0.578/0.305 |
| elastic_transform | 0.6187 | 3663/4102/3656 | 0.445 | 0.320 | 0.570/0.283 |
| pixelate | 0.7242 | 3189/2834/2237 | 0.484 | 0.364 | 0.617/0.315 |
| jpeg_compression | 0.7244 | 3294/2791/2169 | 0.473 | 0.360 | 0.600/0.315 |

## Matching and interpretation

- G1-to-G3: 34,002/54,869 near-error occurrences matched within domain and batch quartile under frozen MSP/entropy/MLS/energy calipers. Failed overlaps are retained in `E0_MATCHED_ANALYSIS.csv`.
- The deterministic greedy matcher inspects at most 32 nearest candidates per G1 occurrence without replacement; its match count is algorithm-conditional, not a claim of globally maximal overlap. Native cosine, feature-distance and class-exact matching were unavailable or not performed.
- Median absolute standardized mean difference across the 90 within-domain G1/G3 comparisons fell from 0.537 to 0.026 for MSP and 0.776 to 0.086 for entropy. The matched admission difference averaged +0.090 (unweighted across domains), but native cosine routing scores were not cached and remain a possible confounder.
- These matched differences are admission and confidence diagnostics, **not update utility**. H1/H2/H3 require counterfactual held-out update outcomes; no proxy label has been substituted.
- No feature-distance, native-cosine, or source-domain adjustment is possible from these NPZs. Class-macro admission in the CSV is descriptive and does not imply class-balanced matching.
- Unknown predicted synsets (most frequent indices) are diagnostics only: n03991062 (9536), n09332890 (7536), n09468604 (6234), n04326547 (4673), n07802026 (4587).
- In particular, examine the defocus/glass/motion/zoom blur ACC rows above; low known ACC does not establish that near errors are beneficial update inputs.
- This is exploratory across 90 dependent domains with overlapping physical images, two matched contrasts per domain and no multiplicity-adjusted utility test. No non-significant result is interpreted as equivalence.
