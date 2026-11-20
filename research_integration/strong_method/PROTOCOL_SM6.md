# SM-6 protocol: mixture-weighted moment alignment for the detection path (frozen 2026-11-17, before any SM-6 outcome)

## Motivation (measured, diag/d13)
Aligning the moments of a known/unknown mixture to source statistics contracts the components that deviate most:
in A0_ALL the unknown feature norm shrinks 32.0 -> 28.6 (known 31.5 -> 30.9), energy d' 1.26 -> 1.49.
With uniform weights this is a by-product. We make it the objective of the detection path.

## Mechanism (detection path only; the classification path is unchanged)
For a batch {x_i} (all admitted) with native routing scores d_i = 100 (1 - max_c cos(f(x_i), w_c)) >= 0:
  w_i = d_i / sum_j d_j
  mu_w = sum_i w_i z_i ,  sigma_w = sqrt( sum_i w_i (z_i - mu_w)^2 )      (z_i = prompted CLS feature)
  L = ||sigma_w - sigma_s|| + ||mu_w - mu_s|| + beta ||S(z) - S(z_raw)||_F
No threshold, no label, no new hyperparameter (weights are the score DOCO already computes). Bootstrap batch: native.

## Arms (run_sm6.py, Places, seed 1)
- POMW_ALL: persistent AdamW (PO_LR step scale) + weighted moments.
- MW_ALL: native optimizer + weighted moments.
References: A0_ALL (uniform, native optimizer), PO_LR_ALL (uniform, persistent).

## Predictions (frozen)
- Mechanism check: unknown/known feature-norm ratio and energy d' larger than the uniform counterpart (diag/d13 recomputed).
- Detection: energy AUROC of MW_ALL > A0_ALL and of POMW_ALL > PO_LR_ALL, each in >= 10/15 domains.
- If the weighted variant does not beat its uniform counterpart, the mechanism claim is dropped and the uniform path stays.
