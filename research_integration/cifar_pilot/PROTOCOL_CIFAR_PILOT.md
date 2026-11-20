# PROTOCOL CIFAR-PILOT: VRDD vs DOCO on CIFAR-10-C + SVHN-C (frozen 2026-11-20, before any outcome)

## Question
Does VRDD's gain over DOCO+P1 on ImageNet-C OCTTA transfer to the standard small-scale open-set TTA benchmark
(CIFAR-10-C with SVHN-C as csOOD), under the same backbone for both methods?

## Benchmark (copied from UniEnt, CVPR 2024, official code `gaozhengqing/UniEnt`, `cifar/main.py`)
- ID: CIFAR-10-C (Zenodo 2535967), **severity 5**, first 10,000 images per corruption (robustbench order, no shuffle).
- csOOD: SVHN-C, the file distributed by UniEnt (gdown id `1IxX_2rtw0_RB4ewADEOB4icW7Idkje8P`), severity 5, first 10,000 per corruption.
- 15 corruptions in UniEnt order (gaussian_noise … jpeg_compression), **continual** (no reset between corruptions).
- Each batch is 100 ID + 100 OOD (batch 200), 100 batches per corruption.
- Metrics: ID Acc, AUROC with **energy** score (logsumexp), FPR@TPR95, OSCR (UniEnt definitions), and H = 2·Acc·AUROC/(Acc+AUROC).
  Report per corruption and the mean over 15.
- Labels are used for evaluation only.

## Backbone and source model (identical for every arm)
- ViT-B/16 timm `vit_base_patch16_224.augreg2_in21k_ft_in1k` (pinned safetensors sha256 32aa17d6…), frozen.
- CIFAR-10 head: a linear layer (768→10) trained on the **clean CIFAR-10 train set** only, on frozen CLS features.
  - Inputs: 32×32 → 224×224 bilinear, P1 normalisation (mean = std = 0.5).
  - Training: full-batch L-BFGS, logistic loss, L2 weight 1e-4, 100 iterations, seed 0. No augmentation and no
    corrupted data.
  - The head is fixed before any TTA run. Its clean CIFAR-10 test accuracy is reported.
- Source statistics for DOCO's alignment loss: DOCO's own recipe (300 clean CIFAR-10 train images with the native
  entropy filter), computed with this head.

## Arms (seed 1)
| Arm | Definition |
|---|---|
| SRC | source model, no adaptation |
| DOCO | DOCO+P1 native: 8 prompts, distance routing d(x) = 100(1 − max cos(φ, w_c)) with w_c = head rows, FIFO 512, KMeans k = 2, L_stat + 0.5·L_reg, lr 0.1, bootstrap 50 steps on batch 0, AdamW recreated each batch |
| VRDD | `PO_LR` classification path (persistent AdamW, lr × 6.5, routed-ID samples) + `PO_LR_ALL` detection path (all samples), prediction from `PO_LR`, OOD score = energy of `PO_LR_ALL`. Everything else identical to DOCO |

No hyperparameter is tuned on CIFAR. All values are taken from the frozen ImageNet configuration.

## Implementation gate (before the pilot, GPU, short)
The CIFAR runner is new code. Before any CIFAR result counts, the same runner is run on ImageNet-C Places365 stream,
domain 0, the first 20 batches, with the P1 sample list. Its DOCO logits must equal the P1 cache bitwise (same check as
the frozen harness). If it fails, the runner is fixed and no CIFAR number is reported.

## Decision rule (frozen)
- PASS if VRDD − DOCO ≥ +1.0 H (mean over 15 corruptions) **and** VRDD Acc ≥ DOCO Acc − 0.30.
  Then: full benchmark on the 5080 (CIFAR-10-C and CIFAR-100-C; SVHN-C far-OOD and a near-OOD set; baselines
  Tent+UniEnt, OSTTA, STAMP, DOCO, VRDD, all on the same ViT; 3 seeds).
- Otherwise REJECT. The result is reported as a negative transfer result and the full CIFAR benchmark is not run.

## Not claimed
Published UniEnt/OSTTA numbers use WRN-40-2 AugMix and are **not** compared with these ViT numbers.

## Clarifications (2026-11-20, written with the runner, before any CIFAR run)
- DOCO's source-statistics entropy filter is `ent < log(1000)/2 - 1` on ImageNet. For C classes it is used as
  `log(C)/2 - 1`, so 0.151 nats for C = 10. This is the same rule with C substituted, not a tuned value.
- Input: uint8 32×32 → float/255 → `F.interpolate` bilinear to 224 (align_corners=False, no antialias) → (x−0.5)/0.5.
  The same transform is used for head features, source statistics and the stream.
- Within each batch the order is 100 ID then 100 OOD (as UniEnt `get_results`).
- The DOCO model is built by the archived runtime (`build_native_model`, as Table 1). After the build, the stream
  starts with the native `reset_model_if_needed(model, 0)`. VRDD arms use `run_sm10.install` unchanged.
- The implementation gate uses the same model-build path with the native ImageNet head and source statistics, and
  feeds the P1 sample list.
- Runner: `research_integration/cifar_pilot/run_cifar.py`. Order: `features` → `head` → `gate` → `run` SRC, A0, PO_LR,
  PO_LR_ALL → `report`. One GPU job at a time.

## Amendment B1 (2026-11-20, before any CIFAR run): batch 32 ID + 32 OOD
UniEnt's 100 + 100 batch does not fit in 12 GB with ViT-B/16, because VRDD's detection path back-propagates through
all 12 blocks for every sample (an ImageNet batch of 64 already reserves ~7.5 GB). Batches are therefore 32 ID + 32 OOD
(64 images, the DOCO/Table 1 batch size), with UniEnt's 50/50 ratio and order (ID then OOD). There are 312 batches per
corruption, so 9,984 ID + 9,984 OOD are used (the last 16 of each set of 10,000 are dropped, as with drop_last).
All arms use the same batches. Published UniEnt numbers were never compared (different backbone), so nothing changes
there.
