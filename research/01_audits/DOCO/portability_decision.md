# Portability Decision

## Decision: NO-GO

The requested GO criterion is not met by the repository as written. Paired pre/post compensation evidence is not exposed, and the normal call mutates prompt, optimizer, EMA prompt statistics, score-pool history, and model mode. The evaluator also provides mixed batches whose unknown contamination changes both routing and adaptation. Although labels are not used by the DOCO learner, target ground truth is available later in `get_metrics`; a valid probe must not use it for routing, fitting, or threshold selection.

## Minimum faithful fallback

Implement a separate audit harness, not a production component:

1. Keep the normal DOCO learner untouched and snapshot its complete model, optimizer, `adapted_prompt_stats`, `ood_scores_pool`, and train/eval mode before each diagnostic batch.
2. Compute `n_raw` from raw CLS features and frozen classifier-head weights on the exact same tensor.
3. On a deep copy, execute the normal DOCO split and ID-only optimization, retaining the predicted mask and learned prompt, but do not use labels.
4. On that copy, compute a declared `n_comp` for every sample from prompted CLS and the same head weights. Record `delta_n`, optional entropy/margin, feature displacement, losses, mask, pool version, and prompt version.
5. Discard the copy and restore the original learner. If measuring the actual continual trajectory, then run the production learner exactly once after evidence capture and record its resulting state separately.
6. Evaluate reproducibility across fixed seeds and batch order, and report batch composition as an analysis variable rather than silently pooling it.

This fallback is faithful to the learned prompt only for the samples and mask used by the copied batch. It does not claim that actual DOCO's OOD branch produces compensated logits; that claim would require a separate explicitly defined prompted-OOD path.

## OFCL and AnaNC compatibility

No OFCL or AnaNC code is present in this repository. DOCO's usable interface is a `PromptViT` wrapper exposing raw/prompted token features `[B,T,D]`, CLS features `[B,D]`, classifier head weights `[C,D]`, and logits `[B,C]`. An OFCL/AnaNC adapter would need to map its feature/prototype representation to the same `[D]` feature space and provide a classifier/prototype bank compatible with cosine scoring. If it exposes only logits, source-statistics alignment and feature displacement cannot be reproduced without an intermediate feature hook. If prototypes are not classifier-head weights, using them would be a new scoring hypothesis, not code-observed DOCO behavior.

## Paper/code distinction

**Paper claim:** domain compensation separates domain shift from semantic novelty through ID-only source alignment, structural preservation, and prompt use for OOD detection.

**Code-observed:** source statistics are raw CLS std/mean; split is KMeans over a persistent pooled max-cosine score; ID samples update a prompt; OOD samples are inferred with the current model after that update; no evidence-pair return path exists.

**Hypothesis:** `delta_n` or feature displacement may discriminate shifted-known from unknown samples. It is scientifically testable only after fixing the model snapshot, score definition, compensation lifecycle, batch protocol, and unknown-contamination analysis above.
