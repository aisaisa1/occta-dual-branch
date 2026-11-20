# GEO-T1 protocol: GEO_K full six-stream Table 1 against DOCO + P1 (frozen before GPU)

- **Status:** written 2026-11-15 and frozen (SHA256 in `BENCHMARK_PROTOCOL.sha256`; files, GEO-FC results and all six P1 references in `FREEZE.json`) before any GEO-T1 GPU execution.
- **Tracker ID:** GEO-T1.
- **Preserved verdict:** the GEO-FC Places365 verdict (INCONCLUSIVE) is kept as is and not revised.
- **Not run:** no other arm, seed, search or method change.

## 1. Fixed method (identical to GEO-FC, imported unchanged)
- `GeoHooks`, `knn_support` (mean of the top-10 cosines to the L2-normalised 20k bank `90bec09f…`), `top_k_mask` (stable), self-state K_t, and the metrics all come from `research_integration/geo_full_continual/` (`run_geo.py`, `geo_lib.py`, verified against the GEO-FC `FREEZE.json`).
- **Per batch:**
  1. native DOCO routing runs once on GEO's own state (one FIFO append, KMeans), giving K_t;
  2. support is computed from the prompt-free raw CLS;
  3. the top-K_t images are admitted;
  4. native DOCO adaptation runs unchanged: admitted logits before the update, rejected logits after it;
  5. GEO keeps its own prompt, FIFO and RNG.
- **Never used:** cached P1 K_t or masks, labels, future batches.

## 2. Streams, baselines and reuse
**Streams:** places365, textures, inaturalist, sun, ssb_hard, ninco (P1 Table 1, `E:\DOCO_PREPROCESSING\FULL_TABLE1_CLEAN\P1\<stream>`). Every stream is COMPLETE under protocol `bdde0a38…`, with:
- 15 domains in the official order and 156 batches of 64 per domain;
- 4,992 known + 4,992 unknown images per domain, severity 5;
- sample IDs equal to `RUNNER_SUMMARY.json`;
- an identical initial prompt (`f2742cce…`), source statistics, optimizer, EMA, FIFO and β;
- a stream-specific config identity (the OOD dataset).

All of this is verified by CPU tests.

**Reuse:**
- **A0** is the cached P1 stream, reused per stream after the stream-specific parity in §3.
- **GEO Places365** is the GEO-FC `runs/main/GEO` run (reused; every artifact hashed in `FREEZE.json`).
- **Each new stream** starts from its own P1 stream start: `stream_start` reproduces `e0028_compat.make_stream_start_model` with the stream as a parameter, and checks the runtime contract and config identity against that stream's `INITIAL_STATE.json`. Domains 1–14 resume from GEO's own boundary of the previous domain.

## 3. Preflight (all must PASS; failures BLOCK the affected stream)
1. CPU tests (`test_table1.py`): stream structure and identity, metric parity on all 90 P1 domains, aggregation rule.
2. `--verify-full`: hashes of the GEO-FC code and Places results, the six P1 references (`samples.npz`, `metrics.json`, boundaries), checkpoint, bank and shared runtime.
3. **Runner equivalence:** the new runner on places365 GEO, 10 batches, is bitwise equal to GEO-FC `det1` (all arrays).
4. **Stream-specific A0 parity** for each new stream on domain 0 from its stream start: logits and masks bitwise P1 at 156/156 batches, ACC and AUROC equal to `metrics.json`, boundary all-equal.
5. **Resume:** A0 textures domain 1, from this runner's own domain-0 checkpoint, is bitwise P1 at 156/156 batches, with boundary all-equal.
6. **Determinism:** GEO textures domain 0, 10 batches, run twice, gives bitwise-equal outputs.
7. **Per GEO batch** (in every run): routing once, FIFO appended once, |used| = own K_t, used = top-K(support). At batch 0 of domain 0, the own mask equals P1.

## 4. Execution
- The five new GEO streams run sequentially, one process per domain.
- A failed domain stops that stream. Its partial outputs are kept, and a stream resumes only from its last complete boundary.

## 5. Table construction (frozen)
**Metrics:**
- per domain: official P1 definitions (ACC on knowns, AUROC of the negative-entropy score with ID positive, H = 2AU/(A + U));
- stream value: mean over its 15 domains;
- **Avg ACC / Avg AUC:** mean of the six stream values;
- **H-score:** mean of the 90 domain H values (the P1 / paper aggregation, `DOCO_PROTOCOL_AUDIT.md`).

**Rows:**
- **DOCO (CVPR 2026), PAPER.** Values are copied from `DOCO_PROTOCOL_AUDIT.md` and not recomputed. They are **not directly comparable**: the paper's AUC uses the energy score with the original preprocessing, while the local rows use entropy AUC with P1.
- **DOCO + P1, LOCAL REPRODUCTION.**
- **DOCO + P1 + GEO_K, LOCAL EXPERIMENT.**

**Column rules:**
- "Gap vs DOCO H" is computed against the DOCO + P1 row.
- "Paper H rank" is N/A, because the definitions are inconsistent.
- "M1 ΔACC vs A1" is N/A (unverified definition).
- A stream with incomplete GEO data is NA.
- A single-stream H is never compared with the six-stream H.

## 6. Diagnostics and decision (no new significance test)
- **Outputs:** `STREAM_DELTA_TABLE.csv` (per stream: A0/GEO ACC, AUROC, H, Δ, ΔFA_U, ΔFR_S, Δpurity, and the H-, AUROC- and ACC-positive domain counts) and `CONTINUAL_TRAJECTORY.csv`.
- **Supplementary, per stream:** the frozen GEO-FC rule (SUPPORTED / NOT SUPPORTED / INCONCLUSIVE, τ = 0.545 pp, FA_U ≤ +2) is reported for each stream as a diagnostic only.
- **Full-table reporting:** six-stream ΔAvg ACC, ΔAvg AUC and ΔH; stream-level sign consistency; six-stream mean ΔFA_U and Δpurity; first-7 versus last-7 domain ΔH.
- **Limits:** one seed and six streams do not establish significance across seeds.
- **Classification:** each conclusion is labelled as one of metric improvement, reliability, causal explanation (not established by this design), or generalisation evidence.
