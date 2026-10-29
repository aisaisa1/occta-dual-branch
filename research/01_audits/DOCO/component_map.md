# Component Map

## Source feature statistics

`DOCO.obtain_src_stat` (`imagenet/method/doco.py:283-323`) builds a timm evaluation transform, reads `ImageNet/train`, batches 64 with shuffle, and runs `forward_raw_features`. It computes raw logits from the same raw features (`300-305`), retains samples with entropy `< log(1000)/2 - 1` (`306-317`), concatenates the first `num_samples` raw CLS vectors (`312-321`), and stores `train_info = (std, mean)`, each `[D]`. Default `D=768`, default sample count 300. It needs source images and source-trained classifier weights; labels are loaded but ignored. Empty selection can make `torch.cat` fail.

## Native knownness / OOD score

`_compute_routing_features` (`75-92`) computes raw CLS `[B,D]`, then uses either raw CLS or prompted CLS `[B,D]` against `vit.head.weight.detach()` `[C,D]`. The maximum cosine similarity `[B]` becomes `ood_scores=(1-max_cos_sim)*100` (`108-113`). This is a cosine-to-classifier-weight score, not entropy/MLS/MSP. If adapted state exists, routing loads the saved prompt into the live model (`79-81`, `59-60`) before computing prompted routing features.

## Dynamic split

`_predict_id_mask` (`94-106`) appends current scores to a deque of max length `gmm_pool_size` (default 512), fits `KMeans(n_clusters=2, random_state=0, n_init=10)` on the full pooled score history, predicts current scores, and defines the lower-score cluster as ID by swapping cluster IDs if center 0 is larger. The code calls this KMeans, despite the variable/config naming `gmm_pool_size`. There is no explicit minimum pool size: a first batch with fewer than two observations can fail; a constant-score pool can produce degenerate KMeans behavior. The boundary is learned from batch/history composition, not a fixed threshold.

## Visual prompt

`PromptViT.__init__` (`imagenet/method/vpt.py:14-27`) creates `prompts` `[1,P,D]`, with `P=8` and `D=768` in the standard ViT configuration, using Xavier-like uniform initialization. `prompt_injection` (`32-39`) inserts prompts after CLS and before patch tokens. `forward_features` (`53-66`) returns prompted tokens `[B,T+P,D]`; `forward_raw_features` (`88-100`) returns unprompted tokens `[B,T,D]`. The prompt is persistent across target batches through `model.prompts` and `adapted_prompt_stats`, not a per-call local tensor.

## Statistical alignment loss

`_compute_raw_id_alignment_loss` (`126-137`) computes raw ID CLS batch mean/std `[D]` and L2 distance to source std/mean, returning `||std-src_std||_2 + ||mean-src_mean||_2`. `forward_and_adapt` (`381-388`) applies the same alignment to prompted ID CLS features and uses it in the optimization loss. The `torch.std` default is used; a one-sample ID subset is therefore numerically problematic (and adaptation is skipped unless count > 1).

## Structural preservation

`forward_and_adapt` (`390-396`) computes pairwise cosine matrices `[N,N]` for prompted features and precomputed raw ID features, then Frobenius distance multiplied by `reg_beta` (default 0.5). The matrix is computed only when `N>1`; `DOCO._refine_existing_prompt` and `_bootstrap_new_prompt` precompute the raw matrix under no-grad (`149-152`, `183-185`). This is batch-internal structure preservation, not a source prototype or label loss.

## State lifecycle and outputs

Initial model/optimizer snapshots are copied at construction (`17-51`). Bootstrap performs `warmup_step=cfg.OPTIM.STEPS` updates and stores `(batch_mean,batch_std,prompt)` in `adapted_prompt_stats` (`170-203`). Later ID batches restore the saved prompt, optimize for `refine_step=1`, then EMA-update that tuple (`139-168`). OOD samples use `_infer_ood` (`213-219`) with whatever prompt is currently live, so an ID update is implicitly propagated to OOD samples, but there is no separate OOD compensation pass or paired raw output. The merged output is logits `[B,C]`, plus three scalar losses and the ID mask (`266-281`).
