# SM-7 protocol: self-ensemble of internal heads on the classification path (frozen 2026-11-17, before any SM-7 outcome)

Inspiration: Li et al., "Self-ensemble for test time adaptation", Neurocomputing 653 (2025) 131038: linear internal classifiers
on intermediate features, trained on source with the backbone frozen; prediction = mean of internal + final outputs; variance
of the self-ensemble lies between that of an independent ensemble and a single model (their Thm 1-2). They list transformers as
future work; here the readout is the per-layer CLS token of the prompted ViT-B/16.

## Heads (source only)
- Features: PromptViT.layers_cls_features (prompt-free) on ImageNet-train, 30 img/class train + 10 img/class val, seed 20261118.
- One linear head per layer 1..11 (AdamW, 40 epochs, cosine lr, wd 1e-4); layer 12 = the pre-trained head.
- Selection rule (fixed now, source-only): greedy forward selection maximising source-val top-1 of the mean-softmax ensemble
  with the final head; stop when no head improves it. The selected set S is the headline; all 11 heads are saved for ablation.

## Arms (run_sm7.py, Places, seed 1): A0SE (native trajectory), POLRSE (PO_LR trajectory). Pure inference readouts under the
post-update prompt; trajectories must equal A0 (bitwise gate) and PO_LR.

## Prediction rule and comparisons
- y_hat = argmax mean softmax over {DOCO/PO_LR output} U {heads in S}.
- Compare at equal compute: POLRSE+SE (1 trajectory) vs K=2/3 trajectory ensembles; report also SE on A0.
- Detection path unchanged (PO_LR_ALL energy); optional ablation: energy of the mean internal logits on the detection path is
  NOT evaluated in SM-7 (no detection-path readouts are logged).
- Pass: SE raises ACC over its own trajectory by >= 0.5 pp in >= 10/15 domains.
