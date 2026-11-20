# MN amendment M1: POOL (stale features) stopped; POOL_FRESH replaces it (written before any POOL_FRESH run)

**What happened with stale POOL.** POOL was stopped after domain 0 of 15.
- **Domain 0 result:** H 63.16 vs P1 67.84 (ΔH −4.69); ACC −5.81; AUROC −2.96.
- **Gates:** all passed, including bitwise P1 at batch 0.
- **Step norm:** 7.83, identical to native, so the update *direction* is what failed.
- **Onset:** ACC is already −3.7 in batches 0–12.
- **Outputs:** `runs/_stopped/POOL_stale_v1/` (domain 0 complete, domain 1 killed at start).

**Diagnosis (engineering).**
- Pooled rows were prompted features computed under *old* prompts. DOCO's EMA keeps 0.999 of the *new* prompt, so the prompt moves fully every batch.
- The pooled residual therefore carries roughly 8 batches of uncorrectable lag, and the current batch is pushed to compensate for it. This is delayed feedback, which produces overshoot.
- It is a defect of the implementation, not a test of H-NOISE.
- **Why stop early:** continuing 14 more domains would have cost about 85 GPU minutes on an arm with this confound.

**POOL_FRESH (replaces POOL in the frozen decision rule).**
- **What it changes:** the pool keeps the last 256 admitted *images*. In every adaptation step, their prompted CLS is recomputed under the *current* prompt, with no grad and in chunks of 64. The moments are taken over [recomputed pool rows ; current rows], and the gradient flows through the current rows only.
- **Unchanged:** everything else, including POOL_N = 256.
- **Effect:** the estimator now has low variance and no staleness bias, at about 4 extra forward passes per batch.
- **Gates:** the batch-0 bitwise P1 gate still applies, because the pool is empty during the bootstrap.

**Other changes.**
- **Storage:** run outputs move to `E:/DOCO_MN/runs`. C: has less than 6 GB free, and an image pool is about 150 MB per domain.
- **Freeze:** the previous freeze is kept as `FREEZE_V1.json`, and the new `FREEZE.json` covers the amended files.
- **Decision rule:** PROTOCOL §5 rules are unchanged, applied to POOL_FRESH.
- **Run order:** POOL_FRESH, then A0 (dual scoring), then ADD_RAND (dual scoring).
