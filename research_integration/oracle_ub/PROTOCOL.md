# UB-E2 frozen protocol: oracle upper bound of the P1 update path on blur (2026-11-13, before any outcome)

## Question

How much held-out H can the *update path* of DOCO/P1 deliver on severity-5 blur if the update
direction were ideal? If even true labels on the natively routed samples cannot move H by a
material amount over native P1, a label-free update improvement for blur has no headroom and the
update path is closed for blur.

## Fixed inputs

- P1 Places365 continual stream, seed 1, severity 5, ViT-B/16 checkpoint SHA256 `32aa17d6…405b`,
  P1 target transform, batch 64, AdamW lr 0.1 (rebuilt every batch by native DOCO), beta 0.5,
  EMA 0.999, refine_step 1. `imagenet/method/doco.py` is not edited; interventions are runtime hooks
  (same mechanism as E1) on a gradient hook, the optimizer builder, and the ID-mask return value.
- Domains: defocus_blur (domain index 3) and glass_blur (index 4).
- Start state: P1 boundary state of the preceding domain, then native P1 replay up to the window
  start. Every replayed batch must reproduce cached P1 logits and routing mask **bitwise**.
- Update window: 20 consecutive batches. glass: batches 0–19; defocus: batches 20–39 (after a
  bitwise native replay of 0–19).
- Held-out probe: the next 16 batches (1,024 images, all of them, stream order): glass 20–35,
  defocus 40–55. Verified before outcomes: zero physical-identity overlap with the window of the
  same domain and between the two probes. Caveat (shared by all arms, inherent to P1): the P1 state
  entering glass has adapted on defocus-corrupted views of the glass-probe identities.

## Arms (all from the same restored mutable state per domain)

| Arm | Update on each window batch |
|---|---|
| NONE | Native DOCO (= P1 replay). Must be bitwise equal to cached P1 on every window batch. |
| ORACLE-CE | Gradient of mean cross-entropy with the **true label** on the true-known images among the native routed-ID set. Routed unknowns receive no loss (oracle also knows they are unknown). |
| ORACLE-ID | Gradient of mean prediction entropy on **all** native routed-ID images (no labels; same set DOCO uses, contamination included). Label-free comparator. |
| FROZEN | Zero gradient, no weight decay: prompt unchanged in window; routing/FIFO still run. Reference only, not part of the decision. |

Budget equality: every arm uses the native P1 routed-ID mask of that batch (taken from the P1
cache and forced on the returned mask; the native FIFO/KMeans call still runs with the arm's own
scores), the same single AdamW step from a freshly built native optimizer, and the arm gradient is
rescaled to the native gradient norm before the step. Because native DOCO rebuilds AdamW every
batch, each step is a first Adam step (≈ lr·sign(g)), so realised step norms are near-identical
by construction; realised live step norms are recorded per batch and must agree with NONE within
1%. The arm's own (unforced) routing decision is logged as a diagnostic.

No hyperparameter is introduced or tuned. No probe result selects anything. All arms and all
evaluation checkpoints are reported.

## Metrics

On the probe: known top-1 ACC, ID-positive negative-entropy AUROC, H = 2·ACC·AUROC/(ACC+AUROC)
(P1 definition), FA_U and FR_S from read-only native FIFO/KMeans routing over the probe in 64-image
chunks. Evaluated before the window and after 1, 5, 10, 20 window steps.
**Primary endpoint: after 20 steps.** Intermediate checkpoints are descriptive only.

Paired bootstrap: 10,000 replicates, seed 20261113, resampling known and unknown probe images
separately with replacement, the same indices for every arm. Per-domain paired differences and a
macro (mean of the two domains, independent resampling per domain). 95% percentile CI.
The CI reflects probe-sampling variance only: one seed, one OOD stream, one trajectory per arm.

## Decision (fixed)

- **Proceed to step 2** iff macro H(ORACLE-CE) − H(NONE) at the primary endpoint is ≥ +0.030 **and**
  its 95% CI lower bound is > 0.
- Otherwise: **close the update path for blur** and report the result as-is.

Block (no decision) on: NONE not bitwise equal to cached P1, forced-mask mismatch, non-finite
gradient/metric, step-norm deviation > 1% from NONE, or a crash.
