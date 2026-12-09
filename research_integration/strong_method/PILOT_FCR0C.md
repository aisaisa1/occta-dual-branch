# PILOT_FCR0C: full-covariance recolouring of the detection branch with a source-train target (stage 0c, frozen)

Date: 2026-12-09. Status: frozen before the script was run. CPU, 3060 stored logits, seed 1, IN-C 6 streams x 15 domains
(90 units), r 0.50. Identification only; no 3060 number goes into the paper.

## Why

FCR stage 0b (PILOT_FCR0.md) was NO-GO on its decision arm (class branch, causal). Its descriptive arm MIX-EMA-VA, which
applied the same causal estimator to branch A as well, raised AUROC by +2.72 (86.90 -> 89.62). That arm was not decided
and had two open problems:
1. Target leak. The target (mu_t, C_t) came from the clean versions of the same known test images.
2. Novelty versus K2. K2 already matches per-dimension mean and SD. If the gain comes from the diagonal, FCR is K2 again.

This stage asks only: does the detection gain survive a source-train target, and does it need the off-diagonal part?

## Fixed design

- Base = TRIADE config T as in 0b: class from 1/2 logsm K2(V) + 1/2 logsm D; score Z(lse K2(A)) + Z(lse D) (RunningZ).
  ACC is the same in every arm (only the score changes).
- Target (mu_t, C_t) for the decision arm: layer-12 CLS (post vit.norm, prompt-free) of the 30,000 ImageNet-TRAIN images
  in E:/DOCO_SM/se/feats_train.npz (30 per class, seed 20261118; timm eval transform; head top-1 0.934 on it).
  No target image is involved.
- Estimator: exactly EMAFC from stage 0b (batch 64, batch mean and covariance ddof 0 over all samples, EMA 0.9 on m and C,
  initialised from the first batch of the stream and carried across domains, shrinkage C_s = 0.9 C + 0.1 diag(C)),
  applied to K2(A) features; score uses lse of the recoloured logits. No parameter is changed or tuned.

| Arm | What changes in the score branch |
|---|---|
| base | none (T) |
| A-TRAIN (decision) | full recolouring, target = train features |
| A-DIAG-TRAIN (control) | same estimator, but A = diag(sqrt(diag C_t)) diag(C_s)^(-1/2): per-dimension only |
| A-VALCLEAN (reference) | full recolouring, target = clean versions of the test knowns, as 0b (leak reference) |

## Parity gate

A-VALCLEAN is the score side of 0b MIX-EMA-VA, so its mean AUROC must equal 89.62 and base must equal T (ACC 71.16, AUROC 86.90) to 0.01. If not, BLOCKED (engineering), no verdict.

## Decision rule (seed 1, 90 units, paired vs base)

GO if all three hold:
- (a) A-TRAIN dAUROC >= +1.00 with AUROC better in >= 60/90 units;
- (b) A-TRAIN dH >= +0.50;
- (c) A-TRAIN - A-DIAG-TRAIN dAUROC >= +0.50 (the off-diagonal part carries the gain).

Otherwise NO-GO. Per-stream dAUROC, A-DIAG-TRAIN and A-VALCLEAN are reported in full whatever the verdict.

If GO, stage 1 (separate frozen spec): seeds 2-3, LAION-C as untouched held-out, ImageNet-C reported as dev (Places365,
SSB-Hard) vs test (Textures, iNaturalist, SUN, NINCO), unknown-ratio sensitivity (the mixture Proposition predicts a
smaller gain at low unknown ratio), 5080 rerun for any paper number. Prior art to cite and compare: TTT++/TTAC, CAFA,
TCA (ICML 2025).

If NO-GO, the FCR line is closed: the ACC side failed causally in 0b and the detection side would then fail here.

## Output

`logs/pilot_fcr0c.md`, `logs/pilot_fcr0c.json` (per unit), `logs/pilot_fcr0c.err`.
