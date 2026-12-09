# DIAG_DRIFTSEP: representation drift and class separation along the stream (descriptive, frozen before any number)

Date: 2026-12-09. Status: frozen before the script was run. CPU, 3060 stored logits, labels used on purpose.
This is a descriptive paper diagnostic, not a method screen: there is no GO/NO-GO and nothing here can change TRIADE or any default.
3060 numbers are identification only. Any number used in the paper must come from rerunning the same script on 5080 outputs.

## Why

The SC-CTTA (KBS 2026) comparison showed two cheap gaps in our evaluation package: (i) no measure of how far the adapted
representation moves from the source, and (ii) no direct measure of class separation, although DSA stage 0 found that
corruption inflates feature variance (ratio 1.1-1.37, Spearman +0.94 with ACC loss). This diagnostic measures both on the
outputs we already have. No method is changed.

## Methods compared (ViT-B feature space only; f = (L - b) W^+, exact because W has full column rank 768)

| id | source of logits |
|---|---|
| DOCO† | seed 1: FULL_TABLE1_CLEAN/P1 samples.npz; seeds 2-3: runs/seedN/A0 |
| V | PO_LR |
| A | PO_LR_ALL |
| K2(V) | FK.K2 replay on PO_LR (the ViT part of the TRIADE class branch) |
| K2(A) | FK.K2 replay on PO_LR_ALL (the ViT part of the TRIADE score branch) |

DINOv2 is not in this feature space and is excluded. Unit = (stream, seed, domain); 6 OOD streams x 15 domains.

## Metrics (fixed now)

Drift to the clean source (seed 1 only, because only seed 1 stores image paths; 90 units; knowns only):
- `cos`: mean per-sample cosine between the method feature of the corrupted image and the frozen source feature of the
  clean version of the same image (cache ck2/clean_logits.npz).
- `cka`: linear CKA between the two known feature matrices (centred).
- `agree`: share of knowns whose argmax equals the frozen source argmax on the clean image.
- `cos` at the target is 1. It mixes corruption damage and adaptation, so it is read as "consistency with the clean source
  representation", not as pure forgetting. Pure forgetting (Test-2, clean ImageNet val with the final frozen model) needs the
  GPU and is queued on 5080 after SM13 and SM14.

Separation (seeds 1-3, 270 units):
- `R_cls` = tr(S_w) / tr(S_b) on knowns with true labels, classes with >= 2 samples; S_b weighted by class counts.
  Lower = better separated. Scale invariant, so K2 rescaling does not bias it. With about 5 samples per class the centroids are
  noisy; the bias is the same for every method on the same samples, so only differences between methods are read.
- `S_ku` = ||m_K - m_U||^2 / ((tr C_K + tr C_U) / 2) with true known/unknown labels; higher = known and unknown further
  apart.
- Reference: `R_cls` of the clean source features of the same known images (seed 1).

## Questions asked before the numbers (direction stated, no threshold)

- Q1. Does every method stay below the clean source in separation, that is R_cls(method) > R_cls(clean)? Expected yes.
- Q2. Is R_cls (per unit, seed 1) negatively related to ACC across domains? Spearman reported per method. Expected yes,
  in line with the DSA variance finding.
- Q3. Does K2 change R_cls relative to its input (K2(V) vs V)? K2 is a per-dimension affine map, so a large change is not
  expected; S_ku is expected to rise for K2(A) vs A (the K2 detection mechanism).
- Q4. Along the domain index (mean over streams, seed 1), does `cos` decline for A (unfiltered updates) more than for V?
  Expected yes if unknown-contaminated updates cause drift.

All four answers are reported as they come out, including the ones against the expectation.

## Output

`logs/diag_driftsep.md` (tables), `logs/diag_driftsep.json` (per unit), `logs/diag_driftsep.png` (stability vs plasticity
scatter, cos along the stream, R_cls vs ACC).
