# GEO-ADD protocol: factorial admission decomposition of GEO_K (frozen before GPU)

**Header**
- **Status:** written 2026-11-16 and frozen in `FREEZE.json` / `PROTOCOL.sha256` before any GEO-ADD GPU execution.
- **Tracker ID:** GEO-ADD.
- **Authorisation:** the user, 2026-11-16 ("iya aku izinkan, segera lakukan audit dan implementasi secara mandiri").
- **Prior verdicts:** GEO-FC (INCONCLUSIVE) and GEO-T1 (NO-GO for GEO_K-replace) are kept unchanged.

## 1. Motivation (from GEO-T1, post-hoc: `geo_full_table1/ADMISSION_DECOMPOSITION.md`)
GEO_K replaces m_t ≈ 7 of about 31 natively admitted images per batch.
- **Swap-ins** are 55–72% unknown. Hypothesis: they drive the AUROC gain, with output entropy rising more on unknowns.
- **Swap-outs** are about 50% known, and 58–74% of those are correctly classified. Hypothesis: they drive the ACC loss.

The two effects cancel in H (six-stream ΔH −0.03). The hypotheses were generated from all six GEO streams, so no stream is a clean hold-out for them. Confirming them requires a new seed later.

## 2. Arms (no new parameter; m_t is set by GEO_K itself)
Per batch, on the arm's own state:
- **N:** native DOCO routing, run exactly once (FIFO append, KMeans k = 2). K_t = |N|.
- **s:** frozen GEO_K support, i.e. the mean of the top-10 cosines of the prompt-free CLS to the 20k source bank `90bec09f…`.
- **T:** top-K_t(s), with a stable sort.
- **In** = T \ N, **Out** = N \ T, **m_t** = |In| = |Out|.

| Arm | Mask returned to DOCO | Role |
|---|---|---|
| A0 | N | reused P1 cache (bitwise-verified harness) |
| GEO | T | reused GEO-FC / GEO-T1. The new runner must reproduce it (equivalence) |
| **ADD** | N ∪ In | candidate: add source-like rejected images, never evict |
| **DROP** | N \ Out | mechanism: eviction effect alone |
| **ADD_RAND** | N ∪ R_m, with R_m = m_t uniform draws without replacement from the batch \ N | control: same size and same pre-update scoring path, no geometry |

**ADD_RAND randomness:** numpy `SeedSequence([20261116, stream_id, domain_index, batch])`. It never touches the torch or KMeans RNG.

**Native DOCO adaptation is unchanged in every arm:**
- one AdamW step;
- the statistic plus structural loss over the returned mask;
- EMA;
- admitted logits taken before the update and rejected logits after it;
- no adaptation if the mask has ≤ 1 image (native rule; counted, not altered).

**Never used:** labels, cached P1 masks or K, future batches.

**Known confounds, controlled or stated:**
- **(a)** ADD and ADD_RAND enlarge the update set. DOCO's structural Frobenius term is not size-normalised, so its weight grows with set size. ADD_RAND matches the size exactly.
- **(b)** Added images are scored with pre-update logits. ADD_RAND has the identical path. ADD − ADD_RAND is therefore clean against both (a) and (b), but ADD − A0 is not.

## 3. Stages
**Stage 1 (DEV).** Places365, all 15 domains, full continual, with ADD, ADD_RAND and DROP. Each arm is sequential and runs one process per domain; each later domain resumes from that arm's own previous boundary.

**Stage 2 (only if the Stage 1 gate passes).** ADD on textures, inaturalist, sun, ssb_hard and ninco, full continual, giving a six-stream Table 1 row. No further arms, seeds or searches.

## 4. Preflight (all must PASS)
1. **CPU tests (`test_add.py`):**
   - mask invariants on 3,000 synthetic batches, including ties;
   - ADD_RAND is deterministic and draws only from the rejected images;
   - the GEO arm reproduces all 14,040 recorded GEO batches (six streams) exactly.
2. `--verify-full`: hashes of the own code, run_table1, GEO-FC frozen code, pins (checkpoint, bank, shared runtime `2c0180d6…`), and all A0 and GEO reference results.
3. **Runner equivalence:** GEO places365, domain 0, 10 batches, bitwise equal to GEO-FC `det1` in every array.
4. **A0 parity:** places365 domain 0, full, with logits and masks bitwise P1 at 156/156, metrics equal, and the boundary all-equal. Then A0 domain 1 for 10 batches from this runner's own domain-0 boundary, bitwise P1 (resume path).
5. **Determinism:** ADD_RAND places365 domain 0, 10 batches, run twice, bitwise equal.
6. **Per batch, in every run:** routing once, FIFO appended once, used = arm mask, the arm invariants hold (ADD ⊇ N with |ADD| = K + m; DROP ⊆ N with |DROP| = K − m), and the batch-0 own mask equals P1.

## 5. Decision rules (frozen; `summarize_add.py`)
**Metrics and threshold:**
- official P1 per-domain ACC, entropy AUROC and H;
- the macro value is the mean over the 15 domains;
- Δ values are in pp;
- τ = 0.5453 pp (GEO-FC relevance bound).

**Stage 1 gate.** All of the following must hold:
- ΔH(ADD − A0) ≥ τ;
- at least 10/15 domains with H > A0;
- ΔH(ADD − ADD_RAND) > 0;
- ΔAUROC(ADD − A0) ≥ −τ.

**Stage 1 verdict:**
- **ADD SUPPORTED (Places365 DEV)** if the gate holds;
- **ADD NOT SUPPORTED** if ΔH(ADD − A0) ≤ 0;
- **INCONCLUSIVE** otherwise.

**Geometry label:**
- **GEOMETRY-SPECIFIC** if ΔH(ADD − ADD_RAND) ≥ τ;
- **GEOMETRY-WEAK** if it is in (0, τ);
- **NO GEOMETRY ADVANTAGE** otherwise.

**Mechanism predictions (reported as true or false, not gates):**
- **P1:** ΔACC(ADD − A0) > ΔACC(GEO − A0);
- **P2:** ΔAUROC(ADD − A0) ≥ ½ ΔAUROC(GEO − A0);
- **P3:** ΔACC(DROP − A0) < 0;
- **P4:** ΔAUROC(DROP − A0) ≤ ΔAUROC(ADD − A0).

**Stage 2 verdict.** Aggregation follows P1 Table 1: the stream value is the mean of 15 domains, Avg is the mean of the 6 streams, and the H-score is the mean of the 90 domain H values.
- **TABLE1 BENEFIT (one seed)** if all of the following hold:
  - six-stream ΔH(ADD − A0) ≥ τ;
  - at least 4/6 streams with ΔH > 0;
  - ΔAvg ACC ≥ −τ.
- **NOT SUPPORTED** if ΔH ≤ 0.
- **INCONCLUSIVE** otherwise.

**Always reported:**
- the ADD − GEO comparison per stream;
- one seed does not establish significance across seeds;
- no paper rank, and the paper row is not comparable (energy AUC).

**Claim labels:** metric (M), generalisation (G), causal (C). A causal claim is limited to the factorial contrasts on this seed.
