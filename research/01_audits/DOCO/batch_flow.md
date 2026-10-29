# Batch Flow And Dependencies

## Loader

`imagenet/octta_data.py:157-220` creates an ID `CustomImageFolder` subset and an OOD dataset whose labels are `-1`, concatenates them, and returns a loader. `_build_loader` at `313-325` uses `batch_size=cfg.TEST.BATCH_SIZE`, `shuffle=True`, `drop_last=True`, four workers, and a seeded generator. Thus DOCO sees mixed, order-dependent batches; incomplete final batches are discarded.

## Per-batch flow

`octta_metrics.py:143-159` moves images and labels to the device, calls `model(imgs)`, and derives entropy, MLS, energy, and MSP from the returned logits. It does not capture raw features, compensation logits, masks, or loss values.

Inside `DOCO.forward`, `doco.py:236-281`:

1. `_split_batch` (`108-124`) computes raw CLS features and a max cosine knownness score, optionally using the saved adapted prompt for routing.
2. `_predict_id_mask` (`94-106`) appends scores to a persistent deque and fits a two-cluster KMeans over the accumulated pool.
3. The batch is divided into `x_id` and `x_ood` (`115-123`).
4. If the ID count is greater than `min_samples_for_adapt=1`, raw source alignment is measured and prompt adaptation runs; otherwise ID samples are inferred without adaptation.
5. OOD samples are always inferred with the current model state, and outputs are merged back to original order.

## Dependencies

- Labels are not read by `DOCO.forward`, but the evaluator supplies mixed ID/OOD composition and later uses labels for metrics. Source labels are loaded by `ImageNet` but discarded in `obtain_src_stat`.
- Batch composition changes raw mean/std, pairwise structural loss, KMeans assignment, and whether adaptation runs.
- Previous target batches affect `ood_scores_pool` and `adapted_prompt_stats`.
- Source data is required before target inference: `setup_doco` calls `obtain_src_stat` and reads `<data_path>/ImageNet/train`.
- A previous adapted prompt changes routing for later batches, but OOD examples themselves do not receive the adapted prompt in the actual output path.
