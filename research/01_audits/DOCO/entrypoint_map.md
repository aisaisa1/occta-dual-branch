# Entrypoint And Registration Map

## Runtime path

1. `imagenet/octta_main.py:43-87`, `evaluate`: parses configuration, loads the base classifier, builds the adaptation wrapper, creates each mixed test loader, and calls `get_metrics`.
2. `imagenet/octta_closed_main.py:115-135`, `evaluate`: equivalent closed-set path.
3. `imagenet/octta_methods.py:28-84`, `build_adaptation_model`: dispatches `cfg.MODEL.ADAPTATION.lower()`; `doco` dispatches to `setup_doco`.
4. `imagenet/octta_methods.py:140-161`, `setup_doco`: wraps the classifier with `doco.configure_model`, creates an optimizer over prompts, constructs `doco.DOCO`, and immediately calls `obtain_src_stat`.
5. `imagenet/octta_metrics.py:134-220`, `get_metrics`: calls the wrapper once per batch under `torch.no_grad()`, stores returned logits/scores, and computes metrics after the stream.

## Configuration

`imagenet/conf.py:81-103` defines update count, optimizer, LR, and weight decay. DOCO-specific defaults are at `154-164`: prompt count 8, EMA alpha 0.999, regularizer beta 0.5, and score-pool size 512. `conf.py:196-215` registers `doco` as a valid adaptation. `conf.py:344-346` adds prompt length to run names.

The ImageNet-C launcher passes `TEST.BATCH_SIZE=64`, `SRC_NUM_SAMPLES=300`, and DOCO beta/prompt overrides (`imgnetcXratio_octta.sh:105-116`).

## Model contract

`imagenet/method/doco.py:38-40` requires a wrapped model with `.vit` and `.vit.head`. `configure_model` at `354-362` creates `PromptViT`, freezes all parameters, re-enables `model.prompts`, moves it to CUDA, and puts the wrapper in train mode. `collect_params` at `365-367` returns only the prompt parameter.
