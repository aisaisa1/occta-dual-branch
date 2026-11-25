# Identification: class-conditional K2 (CK2) for TRIADE, heterogeneity + oracle ceiling

Frozen 2026-11-25, committed before any number of this study was computed. CPU only, RTX 3060 stored logits (IN-C dev),
no GPU, no LAION (LAION stays untouched for a later confirmatory step). Labels are used here ON PURPOSE (identification /
oracle ceiling, never a method). Code: `research_integration/strong_method/diag/pilot_ck2_id.py`.

## Question
K2 calibrates the 768-d CLS feature with ONE set of batch moments for all samples (per dimension, global over the batch,
EMA 0.9, mapped to the global source moments). Is the residual feature shift after K2 class-dependent, and if so, how much
could a class-conditional (or class-group) correction gain at most? A realistic CK2 is designed only if both answers are
positive.

## Data
- Streams: 6 OOD streams x 15 IN-C sev-5 domains x seeds 1-3 (tags main / seed2 / seed3), unknown ratio 0.50 (main protocol).
- Branches: PO_LR (TRIADE class branch) and PO_LR_ALL (TRIADE score branch), raw logits from E:/DOCO_SM/runs; DINOv2-L lc
  logits from E:/DOCO_DB_3060/dinov2_l14_lc/imagenet_c. Global K2 = final_tables_k2.K2 (continual state across domains).
- Features: f = (L - b) W^+ (head of ViT-B augreg2, exact since W has full column rank).
- **Clean pairing:** every known sample of a stream is an ImageNet val image (`.../ImageNet-C/<c>/5/<wnid>/<file>`). Its clean
  version `D:/datasets/DOCO/ImageNet/val/<wnid>/<file>` is passed once through the unadapted source ViT-B (pinned augreg2
  safetensors, d26 checkpoint) with the ImageNet-C geometry (Resize 256 bilinear, CenterCrop 224) and the model
  normalisation (mean = std = 0.5). f_clean = clean source CLS feature of the same image. CPU, cached in
  E:/DOCO_SM/ck2/clean_logits.npz (keyed by `<wnid>/<file>`).
- Residual of known sample i: d_i = f_K2,i - f_clean,i (f_K2 = feature after global K2). Also reported for raw f (pre-K2).

## Q1. Heterogeneity (whisker plots)
Per unit (stream, seed, domain), knowns only, classes with >= 2 samples:
- eta2 = between-class share of the residual variance = sum_c n_c ||mean_c(d) - mean(d)||^2 / sum_i ||d_i - mean(d)||^2.
- Null: the same statistic after permuting class labels within the unit (200 permutations, seed 0).
- Per corruption: mean eta2 over the 18 stream-seed units vs the distribution of the 18-unit mean under the null
  (permutation index shared across units); significant if observed > 95th percentile of the null.
- Whisker figures (PO_LR_ALL, after K2, seed 1, classes pooled over streams): per corruption, box of per-class
  ||mean_c(d) - mean(d)|| / ||mean(d)|| and box of cos(mean_c(d), mean(d)), each beside the permuted-label null box.

## Q2. Oracle ceiling (non-causal, label-informed statistics; correction applied by PREDICTED class to every sample)
For each branch and domain: G = global K2 logits, f_G its feature, c_i = argmax G_i (own branch).
- **O-global:** D = mean over knowns of d; f'' = f_G - D for all samples (oracle residual, not class-specific; control).
- **O-group16:** 16 class groups = k-means (k=16, seed 0, 20 inits) on L2-normalised rows of W (model weights only, no data).
  D_g = mean over knowns of the group of d; f''_i = f_G,i - D_{g(c_i)} (D_g = D if the group has no known sample).
- **O-class:** D_c = mean over knowns of class c of d; f''_i = f_G,i - D_{c_i} (D_c = D if class c has no known sample).
  Logits L'' = f'' W^T + b. Mean correction only (scale stays global).
Configs: **TK** = TRIADE+K2 without DINO (class logsm G(PO_LR), score lse G(PO_LR_ALL)); **T** = TRIADE+DINOv2+K2
(class (logsm + logsm DINO)/2, score Z(lse) + Z(lse DINO), RunningZ as tables_part2). Each with base / O-global / O-group16 /
O-class replacing G in both branches. Metrics ACC, AUROC, H per domain; unit = (stream, domain), seed mean (90 units).

## Decision (fixed now)
**GO** to a realistic CK2 design (pseudo-labels, causal, shrinkage; separate frozen spec) iff both:
- (a) Q1 (PO_LR_ALL, after K2): significant in >= 10 / 15 corruptions;
- (b) Q2 on T: mean dH(O-class - O-global) >= +0.50 with >= 60 / 90 wins, OR mean dH(O-group16 - O-global) >= +0.50 with
  >= 60 / 90 wins. (The class-specific part must beat the oracle global residual, otherwise the gain is not class-conditional.)
Otherwise **NO-GO**: the class-conditional line is closed and reported as such. Everything else is descriptive.
