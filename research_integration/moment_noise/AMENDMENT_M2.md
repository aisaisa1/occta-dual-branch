# MN amendment M2: POOL_FRESH stopped; dual-scored A0 and ADD_RAND only (written before those runs)

**POOL_FRESH, domain 0:** H 63.22 vs P1 67.84 (ΔH −4.63); ACC −5.51; AUROC −3.27.
- This is nearly identical to stale POOL (−4.69 / −5.81 / −2.96), so the M1 staleness diagnosis is **refuted**.
- Every gate passed, and the step norm was 7.83, identical to native.
- **Outputs:** `E:/DOCO_MN/_stopped/POOL_FRESH_v2/` (domain 0 complete; domain 1 killed at start).

**Revised mechanistic hypothesis (untested).** DOCO rebuilds a fresh AdamW every batch and takes one step, so the step has a fixed magnitude of roughly lr·sign(g), regardless of the loss.
- In native DOCO the gradient direction is noisy (sign agreement 0.72 at n = 31, MN-SNR), so successive fixed-size steps partly cancel.
- A low-variance gradient (POOL) makes the same fixed-size steps coherent. This raises the effective step size and causes drift or overshoot.
- If this holds, variance reduction must be paired with a smaller step. That is a new hyperparameter, so it would need its own DEV protocol. It is not run here.

**Decision.** POOL_FRESH is classified NOT SUPPORTED (futility at domain 0, consistent across two implementations). It is not run further.

**Remaining runs (frozen code, unchanged):** A0 and ADD_RAND with dual scoring, Places365, 15 domains each.

**Decision rule.** The PROTOCOL §5 path-attribution rule applies unchanged, with r = ΔAUROC_post_all(ADD_RAND − A0) / ΔAUROC_merged(ADD_RAND − A0):
- **STATE-DOMINANT** if r ≥ 0.5;
- **PATH-DOMINANT** if r ≤ 0.25;
- **MIXED** otherwise.

**Analysis script.** The attribution is computed by `attribution_mn.py`, which uses the same formula and does not modify `summarize_mn.py`.
