# Pre-Update Scoring Validation — Minimal Smoke

Status: **capture parity PASS; CPU score diagnostic complete; STOP before closed-loop continual.**

The capture is isolated under `preupdate_capture_smoke.py`. It builds a plain native DOCO
instance and an instrumented native DOCO instance, then feeds the same three materialized
batches from ImageNet-C `gaussian_noise`. The instrumented instance only records native
intermediates and state; it does not replace routing, KMeans, prompt update, or output merge.

## Smoke parity

| check | result |
|---|---:|
| native mask exact | PASS |
| sample order exact | PASS |
| max absolute final-logit difference | 0.0 |
| batches / samples | 3 / 192 |
| baseline touched | no |

Artifacts: `results/preupdate_smoke_001/parity.json` and `capture/batch_00.npz` through
`batch_02.npz`. Each batch includes raw/routed CLS features, frozen 1000-class head weights,
pre-update raw/routed logits, native cosine/OOD score, FIFO before/after, KMeans centers,
ID-cluster mapping, native mask, labels, paths, and sample indices.

## CPU score comparison on identical pre-update inputs

All five scores use the same 192 samples and causal FIFO/KMeans K=2 boundary.

| score | AUROC_route | FR_S | FA_U | balanced accuracy | admission |
|---|---:|---:|---:|---:|---:|
| native cosine | **0.7665** | 0.2959 | 0.2553 | **0.7244** | 0.4844 |
| normalized squared Euclidean | **0.7665** | 0.2959 | 0.2553 | **0.7244** | 0.4844 |
| raw Euclidean | 0.7569 | **0.2041** | 0.4574 | 0.6692 | 0.6302 |
| MaxLogit | 0.7463 | 0.2143 | 0.4149 | 0.6854 | 0.6042 |
| Energy | 0.7356 | 0.3265 | 0.2766 | 0.6984 | 0.4792 |

Runtime was CPU-only replay time for these three batches. Cosine and normalized squared
Euclidean are equivalent controls; their exact equality is expected. Raw Euclidean has a
different boundary operating point: lower FR_S but much higher FA_U. Energy is more
conservative than raw Euclidean/MaxLogit but did not beat cosine on this small smoke.

## Interpretation limits

- This is one corruption domain and 192 samples, not a D1 continual result.
- Pre-update logits are captured from the native routing representation before the current
  batch's prompt update; they are not the final merged logits stored in old caches.
- The routed representation is raw before the first adaptation and prompted thereafter,
  but every capture occurs before that batch's update. This preserves native causal state.
- No alternate score was fed back into DOCO. No prompt trajectory, ACC, or closed-loop
  continual effect is claimed.

## Next GPU requirement

Before any closed-loop comparison, repeat this capture on every intended arm/stream with
full native parity checks and persist exact score/FIFO/KMeans traces. Then run a separately
authorized small closed-loop pilot, not the full benchmark, comparing the score boundary
and prompt/admission trajectories. The current smoke does not authorize that run.

STOP.
