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
