# Candidate Evidence Hooks

## Proposed quantities

| Quantity | Observable in current code? | Meaningful without changes? |
|---|---|---|
| `n_raw(x)` | Yes, by recording `max_cos_sim` before `_predict_id_mask` at `doco.py:110-113`, or recomputing from `forward_raw_features` and head weights | Yes as native raw cosine knownness; it is not the evaluator's current OOD score |
| `n_comp(x)` | Not as a single current quantity | Only with a declared compensated path. Actual DOCO compensates accepted ID samples, while `_infer_ood` uses current state without compensated features |
| `delta_n` | Not reproducibly from existing return values | Meaningful only if raw and compensated scores use identical input/model/head and compensation is isolated |
| `delta_margin` | Not exposed | Potentially useful if defined from logits or cosine top-1 vs top-2 margins; current code has no such margin |
| `delta_entropy` | Raw/comp logits are not paired | Feasible on an isolated copy, but output paths must be defined explicitly |
| feature displacement | Raw and prompted CLS are both internally available | Feasible as `||z_comp-z_raw||`; prompted CLS includes the learned prompt effect, but is not an OOD response in the actual OOD branch |

## Hook options

1. **Read-only diagnostic hook:** capture raw CLS and raw cosine score in `_compute_routing_features`, then capture prompted routing CLS/cosine before adaptation. This is observational but the prompted value can depend on the persistent prior prompt.
2. **Faithful isolated compensation:** snapshot the complete DOCO learner before a batch; compute `n_raw`; run the normal split/adaptation on a deep-copied model and optimizer; compute a declared compensated score on the same `x`; restore/discard the copy. This preserves the learner trajectory only if the production learner is advanced exactly once separately.
3. **Pure functional probe:** use a cloned prompt tensor and `forward_features` without calling `optimizer.step`, `adapted_prompt_stats`, or `_predict_id_mask`. This measures response to a supplied prompt, but is not the paper's learned compensation.

## Recommendation

Use option 2 for a faithful probe, with two separately named scores: `n_raw = max cosine(raw CLS, head weights)` and `n_comp = max cosine(prompted CLS, head weights)` on the same sample set. Also record prompt version, ID mask, pool state/version, batch ID, losses, and whether the prompt was learned from the current batch. Never use target labels to form the mask or choose thresholds.
