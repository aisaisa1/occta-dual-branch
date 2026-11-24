# PROTOCOL LAION-C (frozen 2026-11-19, before any LAION outcome)

Benchmark: ImageNet-L (ImageNet-LAION-5K) x OOD-L (6 datasets, *-L-6k), intensity level 3, 6 corruptions in order
mosaic, vertical_lines, glitched, luminance, geometric_shapes, sticker. ID:OOD = 1:1 (NUM_EX 5000, NUM_OOD_SAMPLES 5000,
RNG seed 1, batch 64, drop_last) -> 4,992 + 4,992 evaluated images per domain (preflight PASS for all six streams, 0 missing).
DOCO hyper-parameters, P1 preprocessing, checkpoint and source statistics are identical to the ImageNet-C protocol.

Implementation: no shared file is modified. `laion_c/patch.py` (P1 cache builder) and `laion_c/sm_patch.py` (SM harness)
rebind the benchmark constants in memory; protocol version string `doco-table1-laion-p1-v1`.
- DOCO seed 1 = the P1 reference cache (`run_p1.py`, output E:/DOCO_PREPROCESSING/LAION_P1/P1/<stream>).
- Harness validity gate: `run_sm_laion` A0 seed 1 must reproduce the P1 cache logits and routing mask bitwise (3-batch smoke),
  and every VRDD arm's batch-0 bootstrap must match the cache (existing run_sm gate).
- Arms and seeds: DOCO (A0) seeds 1-3, PO_LR seeds 1-3, PO_LR_ALL seeds 1-3; configuration frozen from Places365 ImageNet-C
  (gamma 6.5, K, energy score). No LAION result is used to change any setting.
- Metrics and statistics: as Bab 3 (per domain, mean over 6 domains; 3 seeds; paired tests).

## Amendment L1 (2026-11-20, before any LAION result)
run_p1 imported the shared `preprocessing_table1/runtime.py`, which was overwritten on 2026-11-14 by an older version
(sha256 2c0180d6…: no index adapter, AUC-parity tolerance 1e-12, forward hook not restored between domains). It crashed
on domain 0 (first `expected 3, got 2`, then after an interim adapter fix `ent AUC parity failed: 0.65753099590 !=
0.65753095577`). The ImageNet-C P1 cache was built by the 6 Nov runtime (archive 8a56efef…, tolerance 1e-6, hook restored).
Fix: `laion_c/patch.py` now calls `e0028_compat.install_runtime()` first, i.e. the SHA-pinned archived runtime
(`_runtime_compat_20261114.py`, d9f15e4a…) that every SM harness, including `laion_c/sm_patch.py`, already uses. The
interim adapter is removed. No shared file modified. Also `HF_HUB_OFFLINE=1` (Avast TLS interception of huggingface.co).
Partial output of the failed attempts moved to `E:/DOCO_PREPROCESSING/LAION_P1/_failed_shared_runtime_20261120/`.

## Amendment L2 (2026-11-20, before any LAION SM result)
LAION_P1 completed (6 streams x 6 domains; Places mosaic DOCO+P1: ACC 24.94, AUROC-ent 65.75, AUROC-energy 67.80).
The A0 parity smoke then stopped before batch 0: `geo_add.run_add.verify()` builds the paths of its frozen ImageNet-C
reference files from `G.DOMAINS`, which `sm_patch` had set to the LAION names (KeyError). `sm_patch.py` now runs the
unchanged verify with the ImageNet-C domain names and restores the LAION names afterwards (CPU check: 546 references OK).
No harness, frozen or shared file modified.

## Amendment L3 (2026-11-20, before any LAION SM result)
The A0 smoke then stopped before batch 0: `update_e0.translated()` and `integrity.P1_ROOT` accept only the ImageNet-C P1
image root `D:\datasets\DOCO`, while the LAION P1 cache records paths under its data root `E:\DOCO`. `sm_patch.py` sets the
LAION root for both (identity mapping kept; CPU check on Places mosaic: 3584 registered images present, path list hashes
to the recorded sample_id_sha256). In-memory only.

## Amendment L4 (2026-11-24, 5080 port; frozen before any 5080 LAION run)
The 5080 is an independent evaluation environment (PROTOCOL_PARITY_5080 A2); every LAION arm is rerun there and 5080
numbers are never mixed with 3060 numbers in one table. Port, in memory only (no frozen/shared file modified):
- `port_5080/laion_export.py` (3060, CPU) exports the 3060 LAION P1 sample lists in their recorded order
  (`p1_samples/laion_<stream>.npz`, sha256 of every source in `laion_ref/SOURCE_SHA256.json`) and the 3060 metrics.
- `port_5080/build_p1_laion.py` = `laion_c/patch.py` + `port_5080/build_p1.py` replay (gate: every list hashes to the 3060
  `sample_id_sha256`; sample prefix `E:\DOCO` mapped to `VRDD_DATA_ROOT`, `laion_linux.use_laion_prefix`).
- `port_5080/run_sm_laion_linux.py` = `laion_c/sm_patch.py` (L1–L3) + `run_sm_linux.install`; tags `L_main`, `seed2_laion`,
  `seed3_laion` as on the 3060; writable roots `$VRDD_5080_ROOT/LAION_P1` and `$VRDD_5080_ROOT/work_laion`.
Gates (frozen now):
1. Sanity (A2 applied to LAION, per stream): 5080 DOCO+P1 seed-1 mean ACC and AUROC-energy over the 6 domains inside the
   3060 seed 1–3 range ± 1.0 (`laion_ref/SANITY_3060.json`). The 0.30/0.15/0.30 pp tolerances are reported only.
2. Harness self-consistency: A0 seed 1, Places365, domain 0, 3 batches bitwise equal to the 5080 LAION P1 cache (run_sm8 gate).
3. DINOv2 gross-error gate: argmax agreement with the 3060 LAION DINO logits on the first 256 samples of domain 0 ≥ 0.95
   (not 0.999: JPEG decoding differs between Windows and Linux).
Arms: A0 seeds 2–3, PO_LR seeds 1–3, PO_LR_ALL seeds 1–3, DINOv2-L lc; tables by `port_5080/tables_part2.py` (TRIADE =
class of PO_LR + energy of PO_LR_ALL; K2 and fusion identical to the 3060 tables). No LAION result changes any setting.

## Amendment L5 (2026-11-24, AFTER the first 5080 gate result; user decision, recorded as a deviation)
Gate 1 (sanity) FAILED on Places365: 5080 DOCO+P1 seed 1 mean ACC 25.09 (range [20.86, 25.13], inside), mean AUROC-energy
66.17 (range [59.63, 66.13], 0.04 above the upper bound). Per-domain |dACC| max 3.41, mean 1.08 pp; pred agreement
0.14–0.57 (low-accuracy domains, chaotic DOCO adaptation, Windows/Linux JPEG decoding, cf. A2). The deviation is upward
and the failure mode the gate guards against (broken data/setup) would show as a drop, but the gate was two-sided and is
NOT changed retroactively. Decision of the user: continue. From now on gate 1 is reported only for all six streams
(`LAION_SANITY_REPORT_ONLY=1`), every verdict is printed above Table 2, and the Places365 FAIL is stated wherever the
5080 LAION numbers are used. Gates 2 (harness bitwise) and 3 (DINO >= 0.95) stay blocking. Nothing else changes.
