# MN-POOL protocol: pooled-moment DOCO with same-state dual scoring (frozen before any POOL / dual-scoring GPU run)

**Header**
- **Status:** written 2026-11-16. Frozen in `FREEZE.json` / `PROTOCOL.sha256`.
- **Tracker IDs:** MN-SNR (gradient diagnostic) and MN-POOL.
- **Authorisation:** user, 2026-11-16, option "Uji noise dulu" — run the noise test first and hold GEO-ADD Stage 2.
- **Prior verdicts:** GEO-ADD Stage 1 (ADD SUPPORTED, GEOMETRY-WEAK) is kept. Stage 2 and amendment A1 are PAUSED, not cancelled: one ADD textures domain-0 run was killed at start and archived in `geo_add/runs/_paused_by_user/`.

## 1. Hypotheses (from `NOISE_FLOOR_AUDIT.md` and GEO-ADD Stage 1)
**H-NOISE.** DOCO's per-batch moment alignment uses about 31 admitted 768-d features, and its update direction is dominated by finite-sample noise.
- Lowering the estimator variance, without changing who is admitted, should improve the continual result.
- It should not cost ACC, because no extra unknowns are admitted.

**H-PATH (rival).** DOCO scores admitted images with the pre-update prompt and rejected images with the post-update prompt. The AUROC changes that track the admitted count (DROP −2.24, ADD_RAND +2.21) may therefore partly be a scoring-path artefact.

## 2. Arms (Places365, 15 domains, full continual, one process per domain, each arm resumes its own state)

| Arm | Routing | Update |
|---|---|---|
| A0 | native | native. Must equal P1 bitwise at every batch, which proves dual scoring does not perturb state |
| ADD_RAND | native ∪ m_t uniform rejected (GEO-ADD `add_lib`, unchanged) | native |
| **POOL** | native | L_stat moments over [last 256 detached admitted prompted-CLS rows ; current rows] |

The structural term, optimiser, step count, EMA and everything else are native in every arm.

**POOL_N = 256.** Fixed a priori: the clean-source noise floor at n = 256 (3.36) is about DOCO's own source-statistic error (3.1, 300 images versus 20k). Pooling beyond that would mainly add staleness, because DOCO's EMA weights the new prompt by 0.999. No other value is run.

**POOL implementation details:**
- The pool is empty during the batch-0 bootstrap, so batch 0 must equal P1 bitwise (gate).
- The pool persists across domains through `pool_state.pt`, which is hash-checked.
- It is implemented by overriding the module-level `forward_and_adapt` inside the process. The DOCO source is not edited.

**Dual scoring (all arms).** After each batch, all 64 images are also scored with the pre-update saved prompt ("pre_all") and with the post-update saved prompt ("post_all"):
- the prompt is restored bitwise afterwards;
- there is no RNG use;
- the official merged metric is unchanged.

## 3. Diagnostic MN-SNR (before POOL; no state change)
- **States:** P1 states after domains 0, 4 and 9.
- **Images:** the A0-admitted images of the next domain's first 24 batches.
- **n:** 8, 16, 31 and 64, with 8 disjoint pairs each.
- **Measures:** cosine and sign agreement of ∇(L_stat + β L_reg) with respect to the prompt.
- **Status:** descriptive only, no gate.

## 4. Gates (all runs)
- A0 is bitwise P1 for logits and masks at every batch, the boundary is all-equal, and ACC is equal.
- POOL batch 0 of domain 0 is bitwise P1. Every adapted batch calls the pooled function, and the pool length is ≤ 256.
- ADD_RAND passes the GEO-ADD invariants, its first-batch own mask equals P1, and routing runs once.
- The hashes of the GEO-ADD freeze and of this freeze are verified in every process.

## 5. Decision (frozen, `summarize_mn.py`; τ = 0.5453 pp; official merged metrics; means over 15 domains)
**POOL verdict:**
- **POOL SUPPORTED (Places365 DEV)** if ΔH(POOL − A0) ≥ τ, at least 10/15 domains are H-positive, and ΔAUROC ≥ −τ;
- **POOL NOT SUPPORTED** if ΔH ≤ 0;
- **INCONCLUSIVE** otherwise.

**Predictions (reported):**
- ΔACC(POOL − A0) ≥ 0;
- same-state ΔAUROC_post_all(POOL − A0) ≥ 0.

**Path attribution (ADD_RAND).** Let r = ΔAUROC_post_all(ADD_RAND − A0) / ΔAUROC_merged(ADD_RAND − A0).
- **STATE-DOMINANT** if r ≥ 0.5;
- **PATH-DOMINANT** if r ≤ 0.25;
- **MIXED** otherwise.

**Next action:**
- **If POOL is SUPPORTED:** propose six-stream POOL. This needs a new authorisation.
- **If ADD_RAND is PATH-DOMINANT:** the GEO_K and GEO-ADD AUROC gains are reported as mostly scoring-path effects.

**Scope:** one seed. No significance across seeds is claimed.

**Run order (sequential):**
1. MN-SNR;
2. preflight: POOL 10 batches run twice for determinism, plus A0 domain 0 full;
3. POOL;
4. A0;
5. ADD_RAND.
