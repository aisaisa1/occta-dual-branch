# Mutation Risks And Leakage Review

## Critical risks

- `DOCO.forward` is called inside evaluator `torch.no_grad()`, but `forward_and_adapt` is decorated `@torch.enable_grad()` (`doco.py:380-404`), so it still backpropagates and steps the prompt optimizer.
- `_load_saved_prompt_into_model` replaces `self.model.prompts` with a new `Parameter` (`59-60`). This is a live model mutation during routing, even before an optimizer step; optimizer references can become stale unless rebuilt as the code does in adaptation branches.
- `_predict_id_mask` mutates `ood_scores_pool` (`94-98`). The pool affects future masks and makes scores batch-history dependent.
- `_update_prompt_stats` mutates the persistent EMA tuple (`65-73`), and bootstrap creates it (`198-202`). Target batches therefore affect future routing and adaptation.
- `model.train()`/`model.eval()` toggles occur in adaptation and inference (`139-143`, `205-219`), so mode is also mutable execution state.

## Batch and contamination risks

- The KMeans pool contains scores from both true ID and true OOD samples because the loader concatenates and shuffles them (`octta_data.py:219-220`, `313-325`). The implementation has no ground-truth filtering.
- Source statistics are calculated from entropy-selected ImageNet train examples, not all source data (`doco.py:300-321`); selection is label-free but requires source access.
- The adaptation loss uses the predicted ID subset. False-positive OOD samples contaminate source alignment and structural preservation; false-negative shifted-known samples are excluded.
- The actual OOD inference path uses `self.model(x_ood)` after any ID adaptation (`213-219`), so the live ID-learned prompt is implicitly propagated, but there is no clean pre/post pair or separate compensated-OOD diagnostic output.
- `min_samples_for_adapt=1` and condition `x_id.shape[0] > 1` mean zero/one predicted ID samples bypass adaptation. Empty ID/OOD branches are handled, but empty/degenerate KMeans pools are not explicitly guarded.

## GO/NO-GO implication

Directly adding logging around `DOCO.forward` is **NO-GO** for the requested non-persistent probe: it changes no labels, but it observes and participates in a stateful, batch-dependent learner and cannot recover a pre/post pair from returned values. A cloned model/optimizer and explicit snapshot/discard boundary are required.
