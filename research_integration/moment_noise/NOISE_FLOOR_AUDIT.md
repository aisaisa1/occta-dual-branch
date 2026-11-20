# DOCO moment-alignment noise-floor audit (CPU, 2026-11-16, descriptive)

**Question.** Is DOCO's batch statistic loss L_stat = ||std_b − std_s|| + ||mean_b − mean_s|| (768-d prompted CLS; source stats from 300 images) dominated by finite-sample noise at the admitted batch sizes (about 31 of 64)?

**Method.**
- Data: the 20,000 clean source raw-CLS features `native_source_prototype.npy` (`90bec09f…`). These are the same layer and source transform as DOCO's `train_info`.
- For n images drawn at random (300 draws each), compute L_stat against the full-bank moments.
- There is no domain shift, so this value is the *floor* of L_stat caused purely by batch size.

| n (admitted) | 8 | 16 | 24 | **31** (A0 mean) | **38** (ADD / ADD_RAND) | 48 | 64 (all) | 256 |
|---|---|---|---|---|---|---|---|---|
| E[L_stat] noise floor | 19.17 | 13.59 | 11.04 | **9.70** | **8.81** | 7.79 | 6.73 | 3.36 |

**How these compare with other measured quantities:**
- **DOCO's own source-statistic error** (`train_info` from 300 entropy-selected images, versus the 20k-bank moments): ||Δmean|| 1.74 and ||Δstd|| 1.40. The std ratio (median) is 0.989. The error is small relative to the floor.
- **Observed target L_stat**, first batch: 18.0 (brightness) and 26.2 (glass) (`LOSS_CONFLICT.csv`; pre-P1 diagnostic, single batch, order of magnitude only). The floor at n ≈ 24–34 is therefore about 40–55% of the observed loss.

**Reading (hypothesis, not established).** A large share of DOCO's alignment loss, and plausibly of its gradient, fits per-batch sampling noise rather than domain shift. This would explain the dose-response seen across our interventions:
- **Fewer admitted images is worse:** HCP CP A1 (about 20/batch, −2.3 H, P0 protocol) and DROP.
- **The same count with different composition is about neutral:** GEO_K (six-stream ΔH −0.03).
- **More admitted images is better, almost regardless of which ones:** ADD +0.74, ADD_RAND +0.71 on Places365.

**Confound.** DOCO's structural Frobenius term also grows with n (not size-normalised).

**Decisive test (GPU, not yet run).** On a fixed state, measure the gradient signal-to-noise ratio, cos(∇L(batch A), ∇L(batch B)) for disjoint same-domain batches, as a function of n.
