# GEO-FC protocol: GEO_K (self-state admission count) vs DOCO + P1, full continual Places365-C (frozen before GPU)

- **Status:** written 2026-11-15 and frozen (SHA256 in `PROTOCOL.sha256`; all files in `FREEZE.json`) before any GEO-FC GPU execution.
- **Tracker ID:** GEO-FC (non-numeric).
- **Preserved verdicts:** E0021 (GEO_K DEV +1.36 pp), E0028 (VAL −0.49 pp, NO-GO), E0029 (one-step +0.25), E0033, E0036 and the RBD branch, which is **PAUSED, not falsified**.
- **Not done:**
  - no other OOD stream, D-arm, MOB, CGDC or tuning;
  - no shared runtime, `doco.py` or earlier artifact is modified.

## 1. Question
When both evolve on their own trajectories through the complete stream, does GEO_K improve known-class ACC, OOD AUROC and H over native DOCO + P1?

## 2. Stream and arms
**Stream:** exactly P1 Table 1, Places365:
- ImageNet-C severity 5 with Places365-C;
- 15 corruptions in the official order, gaussian_noise → … → jpeg_compression;
- 156 batches of 64 per domain (4,992 known + 4,992 unknown);
- sample order equal to the cached P1 `paths` (sample-ID hash checked per domain);
- P1 image root `D:\datasets\DOCO` and P1 eval transform;
- RNG_SEED 1, checkpoint `32aa…`, source statistics from the P1 stream start (contract-verified).

**Arms:**
- **A0 (native DOCO + P1).** The verified cached P1 stream (`E:\DOCO_PREPROCESSING\FULL_TABLE1_CLEAN\P1\places365`, protocol `bdde0a38…`) is **reused**. This is allowed only if the preflight shows that this harness reproduces it bitwise (§5, items 3 and 10). Otherwise A0 is rerun with this harness.
- **GEO (GEO_K, self-state admission count).** For every batch B_t, on GEO's **own** persistent state:
  1. DOCO's native `_split_batch` computes the routing features once. The native `_predict_id_mask` runs **once**: one FIFO append of the batch's scores, KMeans on GEO's own FIFO. The result is the native mask on GEO's state, and K_t^GEO = its sum.
  2. The frozen GEO_K score s(x) = mean of the top-10 cosines between the L2-normalised prompt-free raw CLS (`forward_raw_features(x)[:, 0]`, as returned by `_compute_routing_features`) and the L2-normalised 20k clean-source bank `native_source_prototype.npy` (`90bec09f…`). This is identical to `p3b_core.run_p3b.Evidence.support`.
  3. The admitted mask is the top-K_t^GEO by s, with stable descending argsort and ties broken by the smaller index (`admission_rules._top`). K = 0 gives an empty mask and K = 64 gives all images.
  4. That mask replaces the returned routing mask. Everything else is native DOCO:
     - the admitted logits come from `forward_and_adapt` **before** the prompt step;
     - the rejected logits come from `_infer_ood` **after** the step;
     - one refine step (50-step bootstrap on the first adapted batch), fresh AdamW, EMA, L_stat + β·L_struct.
  5. GEO's prompt, saved statistics, FIFO and RNG carry to the next batch and across domains. There is no reset except native domain-0 reset semantics.

**What GEO never uses:** labels, future batches, cached P1 masks or logits, and cached P1 counts. The cached P1 file is read for `paths` (stream order) and `labels` (offline evaluation only); in the GEO process its logits and masks are only touched by the batch-0 identical-start gate.

**Deviation from the frozen 20-step GEO_K (E0021 / E0028), recorded explicitly.**
- There, K_t was the cached P1 native count. Here K_t is GEO's own native count.
- This is a necessary extension for a deployable closed loop, and it is **not** bitwise identical to the earlier GEO_K experiments.
- The scoring function, kNN k = 10, bank and tie-breaking are unchanged.

## 3. Execution
- **One process per (arm, domain).**
  - Domain 0 is built with the verified `e0028_compat.stream_start.make_stream_start_model`: the runtime contract and config identity equal P1 `INITIAL_STATE.json`.
  - Domain i > 0 restores the arm's **own** `boundary_state.pt` from domain i − 1, with the archived runtime's `load_boundary_state` (CPU-restored statistics, F0011) and an aliasing check.
- **Boundary checkpoints:** written after each domain. A run is resumed only at domain boundaries, from the arm's own checkpoint.
- **Interruption:** an interrupted domain is rerun from its start boundary into a new directory. The partial directory is kept and renamed.

## 4. Recorded per batch and per domain
**Per batch:**
- domain, batch, native K on the arm's state (`K_own`), selected count, overlap of own and used masks;
- saved-prompt step norm and prompt norm (whether a prompt update happened is recorded as `saved_step_norm`);
- FIFO length, wall time;
- per-sample prediction, negative-entropy score, used mask, own mask and support (`outputs.npz`).

**Per domain** (official P1 definitions, parity-tested on all 15 cached P1 domains):
- ACC on knowns;
- AUROC of the negative-entropy score with ID positive;
- H = 2·ACC·AUROC/(ACC + AUROC);
- FA_U, FR_S, admitted count and purity (labels: evaluation only);
- runtime and peak VRAM.

## 5. Engineering preflight (all must PASS; failure is BLOCKED)
1. No other research GPU process is running.
2. Hashes: checkpoint, source bank, shared runtime, P1 references, and this protocol and code (`FREEZE.json`).
3. **A0 parity:** this harness on domain 0 from the stream start reproduces P1:
   - logits and routing mask bitwise at all 156 batches;
   - ACC and AUROC equal to `metrics.json`;
   - boundary state all-equal to the P1 boundary.
4. **GEO selector:** at the P1 state before glass batch 0, the hook's support equals the E0024 Evidence support (max \|Δ\| ≤ 1e-6), and top-K_t(cached) equals the frozen `set_GEO_K`.
5. **Self-state count:** at every GEO batch, \|used\| = \|own native mask\|, used = top-K(support), with exactly one `_compute_routing_features` and one `_predict_id_mask` call.
6. **Identical start:** GEO domain 0 starts from the same verified stream-start state as A0. At batch 0, GEO's own native mask equals the P1 batch-0 mask.
7. **FIFO once:** after every GEO batch, FIFO = (FIFO before + this batch's 64 scores) truncated to 512.
8. **Forward order:** the native code path is unchanged (only the returned mask is replaced). The A0 bitwise parity validates the harness.
9. **Independent states:** separate per-arm checkpoint chains, with no shared objects across processes.
10. **Deterministic resume:**
    - A0 domain 1, run from this harness's own domain-0 checkpoint in a new process, reproduces P1 domain 1 bitwise (logits, masks, boundary).
    - GEO determinism: GEO domain 0, first 10 batches, run twice in separate processes, gives bitwise-equal outputs.

## 6. Evaluation and frozen decision
**Primary:** the official aggregation, macro over the 15 domains of per-domain ACC, AUROC and H (pp), with Δ = GEO − A0.

**Also reported:** pooled cumulative ACC, AUROC and H over all 149,760 samples (labelled as such); cumulative per-domain trajectories; per-domain deltas; DEV {shot, defocus, glass} and VAL {gaussian, motion, zoom, frost} subsets (descriptive only).

**Relevance bound:** τ = 0.545 pp, E0034's 20-step single-swap trajectory noise.

**Verdicts:**
- **CONTINUAL BENEFIT SUPPORTED** iff macro ΔH ≥ τ, ΔH > 0 in ≥ 10/15 domains, macro ΔAUROC ≥ −τ, and macro ΔFA_U ≤ +2.0 pp.
- **CONTINUAL BENEFIT NOT SUPPORTED** iff macro ΔH ≤ 0.
- **INCONCLUSIVE** otherwise.
- **BLOCKED** if any preflight or per-batch gate fails.

**Flag:** an ACC-for-AUROC trade is flagged when macro ΔACC > 0 and ΔAUROC < −τ.

**Interpretation limits:**
- This is one stream, one seed, and one trajectory per arm. No statistical significance is claimed, and batches are not treated as independent replicates.
- No domain, horizon or metric is chosen retrospectively.
- Results are interpreted alongside E0021 (DEV positive) and E0028 (VAL negative).
