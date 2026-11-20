# PROTOCOL SM9: harder prompt updates via stochastic depth (frozen 2026-11-19, before any SM9 outcome)

## Hypothesis
DOCO/VRDD adapt the prompt through a ViT whose dropout and stochastic depth are all 0. Making the update forward pass
noisier ("harder training"; dropout-style regularisation) should make the learned prompt less fitted to the noise of a single
64-image batch and improve the classification path's ACC. Inference stays deterministic.

## Arms (harness run_sm8.py)
- `PO_LR_DP10`: PO_LR (persistent AdamW, lr x 6.5) + DropPath in every block during **refine** updates only, timm-style linear
  rate dpr_l = p_max · l/11 for blocks l = 0..11, p_max = 0.1.
- `PO_LR_DP20`: same with p_max = 0.2.
- Bootstrap (stream batch 0, 50 steps) and every inference forward: DropPath off (drop_prob = 0) → batch-0 parity gate unchanged.
- Randomness: torch.manual_seed(10_000·seed + domain_index) at each domain start (reproducible).

## Screen (Places365 ImageNet-C, seed 1, 15 domains), decision rule (frozen)
Compared with PO_LR seed 1 (ACC 67.15), own-path ACC (mean of 15 domains):
- PASS if ΔACC ≥ +0.30 and ACC better in ≥ 9/15 domains → run seeds 2, 3 on Places; if the 3-seed mean ΔACC ≥ +0.30,
  the better p_max replaces PO_LR as the VRDD classification path for the held-out evaluation (declared as an amendment).
- Otherwise REJECT (reported as a negative result). Only the better of the two p_max values may proceed.
The detection path is not changed by this protocol.
