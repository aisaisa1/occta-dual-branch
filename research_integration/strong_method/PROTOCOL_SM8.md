# PROTOCOL SM8: control C3 — persistent SGD with momentum (frozen 2026-11-19, before any SM8 outcome)

## Question
Is the classification-path ACC gain of PO_LR specific to AdamW's per-coordinate normalisation (m̂/√v̂), or does any
optimizer whose state persists across batches (gradient averaging) give it?

## Arm `PS_LR` (harness `run_sm8.py` = `run_sm5.py` + this arm; run_sm5.py itself unchanged)
- Bootstrap (stream batch 0, 50 steps): native DOCO AdamW, lr 0.1, fresh — identical to every other arm. Its state is NOT carried.
- Refine steps (every later batch, 1 step): `torch.optim.SGD([prompt], lr=η_s, momentum=0.9, dampening=0, nesterov=False,
  weight_decay=0)`; the momentum buffer persists across batches and domains (saved as `po_state.pt`, hash-checked on resume).
- Everything else (routing, loss, β, admission = native ID candidates, inference branch) is native DOCO.

## Step-size calibration (fixed once, before the full run)
- Target: median refine step norm of native DOCO, 0.1·√6144 = 7.84 (the same matching principle as PO_LR's γ = 6.5).
- Calibration smoke: Places365, seed 1, domain 0, first 20 batches, η_s = 0.01. Measure the median `saved_step_norm` over
  batches 1–19, then set η_s* = 0.01 · 7.84 / median (SGD step = η_s · buffer, linear in η_s for a given buffer).
- η_s* is written to `logs/sm8_calibration.json` and is not changed afterwards. Calibration logits are not evaluated.

## Runs
Places365, seeds 1, 2, 3 (tags main/seed2/seed3), 15 domains each. Prompt seed initialisation as in run_sm5.

## Decision rule (frozen)
Paired per seed against PO_LR (same seed) and DOCO (same seed), mean over 15 domains, entropy score (own path):
- If PS_LR ACC ≥ PO_LR ACC − 0.30 on mean of 3 seeds → the gain is generic to persistent state (report as such).
- If PS_LR ACC ≤ DOCO ACC + 0.30 → the gain is specific to AdamW normalisation.
- Otherwise: partial (report the fraction (PS_LR − DOCO)/(PO_LR − DOCO)).
Either outcome is reported; VRDD's configuration is not changed by this control.
