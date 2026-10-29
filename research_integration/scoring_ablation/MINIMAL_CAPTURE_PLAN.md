# Minimal Capture Needed for a Valid Raw-Euclidean Router Ablation

This is a specification only. It was not executed in this diagnostic and does not
modify the baseline.

## Required same-forward fields

At the native `_compute_routing_features` boundary, before prompt update and before
any merged output is returned, capture per sample:

- raw routing feature vector `raw_cls`;
- the prototype/head matrix used for cosine routing;
- the exact native `max_cos` and `ood_score=(1-max_cos)*100`;
- batch index, stream/domain index, and FIFO pool state hash;
- final native `id_mask` for parity.

The capture must be passive, preserve one `model(imgs)` call per batch, preserve
`deque(maxlen=512)`, KMeans `K=2`, `random_state=0`, `n_init=10`, and record the
cluster-center mapping. No alternate score may affect the live route in this capture.

## Derived controls

- normalized squared Euclidean: `||u-v||^2 = 2(1-cos(u,v))` only when both vectors
  are unit-normalized; this is an equivalence control, not a new independent router;
- raw Euclidean: `min_j ||raw_cls - prototype_j||_2`, requiring the captured vectors;
- MaxLogit/Energy: must be captured from the pre-update/raw readout if proposed as a
  router. The current cache logits are final outputs and are diagnostic only.

## Acceptance gates

1. Exact mask parity for native cosine replay on every domain, or an explicit stored
   score/pool trace explaining any tie difference.
2. Score orientation and scaling checked on the same sample order.
3. Alternate scores evaluated offline first; no closed-loop run until parity is closed.
