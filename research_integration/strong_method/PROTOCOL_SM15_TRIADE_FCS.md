# PROTOCOL SM15 / TRIADE-FCS (frozen before any SM15 number)

Line: TRIADE only (TRIADE-MLL2 = T-M1, SM13 CONFIRMED). PACE is not changed; it is the comparator.

## Hypothesis

TRIADE loses to PACE on near-OOD because every calibration in branch A is diagonal (K2, RunningZ), while the near-OOD
separation sits in the off-diagonal feature structure. Full-covariance recolouring (FC) of the branch-A feature towards
**offline source statistics** fixes this. Evidence that motivated SM15, all seen before this spec:
- FCR-0c (3060, IN-C seed 1): FC with a 30k ImageNet-train target, +2.18 AUROC, gain entirely off-diagonal.
- PILOT_TRIADE_FC (3060, bbfd377): decision arm FC-300 NO-GO, because a 768x768 covariance from 300 samples is rank <= 299.
  Reference FC-30k: IN-C seeds 2-3, +1.08 H vs T and +1.10 vs PACE (62/75); LAION-C int 3, +0.59 vs PACE (34/36).
  ssb_hard and ninco gain most, iNat and SUN lose slightly.

**Seeds do not change images.** The DINOv2 caches carry no seed and `tables_part2` asserts identical labels across seeds,
so seeds 1-3 share sample sets and order. Seeds re-draw only adaptation randomness. The IN-C and LAION-C intensity-3
images are therefore all seen by FC-30k. The only held-out data left in our benchmarks is **LAION-C intensity 1**: the
same 6 corruptions and 7 datasets at intensity level 1, present on the 3060 under `E:/DOCO/*/<corr>/intensity_level_1`.

## System (nothing tuned)

TRIADE-FCS = T-M1 with branch A recoloured:
- class = argmax (logsm K2(PO_LR_MLL2) + logsm D) / 2, unchanged from T-M1.
- score = Z(lse W·FC(feat K2(PO_LR_ALL)) + b) + Z(lse D).

FC is EMAFC exactly as in FCR-0b/0c and PILOT_TRIADE_FC:
- batch 64, EMA 0.9 on the test batch mean and covariance, shrinkage Cs = 0.9 C + 0.1 diag C on that running test
  covariance (the 30k source target is used unshrunk);
- map A = Ct^{1/2} Cs^{-1/2}, output (x - m) A^T + mu_t;
- one state per stream, carried across domains.

Source target `strong_method/diag/fcs_source_stats_30k.npz`, sha256
9dd99626469ece89085efcd4842833690ff82d6be54687063f38ffafc7c9983e. It holds mu, C, Ct_half (= C^{1/2}, no ridge) and
sd = sqrt diag C, from 30,000 ImageNet-train final CLS features of the P1 ViT-B (`E:/DOCO_SM/se/feats_train.npz`,
X[:, -1]; head top-1 91.97 %). Size 9.5 MB. No source image is used at test time.

Source-budget disclosure, required in any paper table: TRIADE-FCS uses one offline mean and covariance of 30k source
features. DOCO uses 300 source samples. Comparable precedent: TTT++ and TTAC use full source statistics, EATA uses 2,000
source samples for Fisher.

## Arms (all from stored logits, CPU)

| arm | class | score |
|---|---|---|
| PACE | K2(PO_LR) + D | Z(lse K2(PO_LR)) + Z(lse D) |
| T | K2(PO_LR) + D | Z(lse K2(PO_LR_ALL)) + Z(lse D) |
| T-M1 | K2(PO_LR_MLL2) + D | as T |
| T-FCS | as T | FC on A (port check only) |
| **T-M1-FCS** (decision) | as T-M1 | FC on A |
| T-M1-FCDIAG (control) | as T-M1 | same EMA state, per-dimension map to sd, mu |

## Gates (any failure gives BLOCKED; no rule is read)

- P1: T and PACE equal `tables_part2.stream_seed` 'TRIADE+DINOv2+K2' and 'F+K2+DINOv2' per domain, max |d| <= 1e-9
  (stage 1 only).
- P2: T-M1 equals `PACE_FINAL/16_triade_mll2/stage2_per_domain.csv` T-M1|acc/auroc/h, max |d| <= 1e-9 (stage 1 only).
- P3: label sequences of PO_LR, PO_LR_MLL2, PO_LR_ALL and DINOv2 are identical per domain.
- P4 (port parity, stage 1): the 5080 mean of (T-FCS - T) over all domains and seeds lies within 0.20 H of the 3060
  value. The 3060 values are IN-C +0.9543 and LAION-C int 3 +0.2103.
- P5: sha256 of the source-stats file equals the value above.
- Numerical note: the FC arms are not bitwise reproducible across BLAS thread counts or machines. eigh round-off flips
  single AUROC pairs; one pair is 4.0e-6 points at 4,992 x 4,992. The 3060 self-test therefore requires T and PACE
  <= 1e-9 and the FC arms <= 1e-4 against PILOT_TRIADE_FC. Measured: 1.2e-5, i.e. 3 pair flips.

## Stage 1: stacking check on seen images (5080, CPU, no GPU)

Data: IN-C sev 5 seeds 1-3 (5 confirmatory streams; Places365 is dev and descriptive only) and LAION-C int 3 seeds 1-3.
Unit = stream x domain, seed mean; CI95 = cluster bootstrap over stream-seed clusters, B 10000, seed 0.

Stage 1 PASS, which only authorises stage 2, if all of the following hold:
- S1a: IN-C T-M1-FCS - T-M1 mean dH >= +0.50, CI lower > 0, wins >= 45/75.
- S1b: IN-C T-M1-FCS - PACE mean dH >= +0.30.
- S1c: LAION-C int 3 T-M1-FCS - PACE mean dH >= +0.30, and T-M1-FCS - T-M1 >= 0.
- S1d: IN-C T-M1-FCS - T-M1-FCDIAG mean dAUROC >= +0.50.

Otherwise STOP. Stage 2 is not run and SM15 is closed as "FC does not stack on T-M1".

## Stage 2: held-out confirmation, LAION-C intensity 1 (5080, GPU, only after stage 1 PASS)

Data and pipeline follow PROTOCOL_LAION exactly, with only the intensity level changed (amendment A15-L1, written before
any intensity-1 number):
- Same 6 corruptions, the same per-stream samples in the same order as intensity 3, ID:OOD 1:1, batch 64, drop_last.
  Lists are `port_5080/p1_samples/laion1_<stream>.npz`, derived on the 3060 from `laion_<stream>.npz`: `intensity_level_3`
  becomes `intensity_level_1`, and the OOD-L suffix `_<corr>_3.<ext>` becomes `_<corr>_1.<ext>`. Labels and batch_idx are
  copied; the int-3 preds and scores are dropped. sha256 values are in `laion1_LISTS.json`. All 359,424 paths exist on the
  3060 (E:/DOCO).
- P1 cache (A0 seed 1) is the harness reference. Arms PO_LR, PO_LR_MLL2 and PO_LR_ALL, each seeds 1-3. DINOv2-L lc logits.
- Tags: L1_main, seed2_laion1, seed3_laion1.
- If any intensity-1 file is missing on the 5080, stop as BLOCKED and list what is missing. Do not generate or substitute
  data. The OOD-L intensity-1 sets were generated locally and cannot be downloaded, so the user decides whether they are
  copied from the 3060.

Decision set: 6 streams x 6 domains, seed mean, 36 units; CI over 18 stream-seed clusters.

**CONFIRMED** if all of the following hold:
- D1: T-M1-FCS - PACE mean dH >= +0.30, CI lower > 0, wins >= 24/36.
- D2: T-M1-FCS - T-M1 mean dH >= 0.
- D3: near-OOD (ssb_hard, ninco) T-M1-FCS - T-M1 mean dAUROC > 0.

Otherwise NOT CONFIRMED, and TRIADE stays T-M1.

Report every arm with ACC, AUROC and H, per stream, near-OOD versus far-OOD, and runtime of the FC map (ms per batch).

## If CONFIRMED

TRIADE-FCS becomes the TRIADE system. The paper reports it with the source-budget disclosure and the full ablation
(T, T-M1, T-M1-FCDIAG, T-M1-FCS). Next would be the unknown-ratio check under a new spec. No PACE number changes.

## Code

`strong_method/sm15_fcs_analyze.py`. Modes: `selftest3060`, `stage1`, `stage2`. Output `port_5080/PACE_FINAL/19_triade_fcs/`.

## Amendment A15-L1 (2026-12-12, 5080; written before any intensity-1 number)

Seen before this amendment: stage 1 results (STAGE1.md, PASS) and the intensity-1 file inventory (I1_INVENTORY.json,
359,424 / 359,424 present). No intensity-1 image has been run through any model.

How intensity 1 is switched (in memory, new files only; no hash-pinned or frozen file is edited):
- `laion_c/patch_i1.py` imports the unchanged `laion_c/patch.py`, then rebinds `SEVERITY` 3 -> 1, `PROTOCOL_VERSION` ->
  `doco-table1-laion-p1-v1-i1` and `FROZEN_CONFIG["severity"]` -> 1 in preprocessing_table1.{protocol,preflight,runtime}.
- `laion_c/sm_patch_i1.py` does the same after the unchanged `laion_c/sm_patch.py` (archived runtime, G.DOMAINS, L1-L3).
- `port_5080/build_p1_laion1.py` = build_p1_laion.py with patch_i1 and the lists `p1_samples/laion1_<stream>.npz`
  (build_p1.py imported unchanged). `port_5080/run_sm_laion1_linux.py` = run_sm_laion_linux.py with sm_patch_i1 and a
  check that SEVERITY == 1 and the i1 protocol string are active. `port_5080/run_stream_laion1.sh` = run_stream_laion.sh with
  the intensity-1 roots. The OOM retry and copy steps follow `sm13_sm14_chain.sh` in `port_5080/sm15_stage2_chain.sh`.
- Roots: `VRDD_LAION_P1_ROOT = $VRDD_5080_ROOT/LAION1_P1/P1`, `VRDD_LAION_WORK_ROOT = $VRDD_5080_ROOT/work_laion1`.
  Tags `L1_main`, `seed2_laion1`, `seed3_laion1`. `work_laion1/DOCO_SM/src_stats_ml.pt` is a byte copy of the intensity-3
  file (sha256 2fb04f78..., identical for IN-C and LAION int 3); it holds ImageNet source statistics, not target data.
- Harness arms PO_LR and PO_LR_ALL with `VRDD_HARNESS=run_sm8`, PO_LR_MLL2 with `VRDD_HARNESS=run_sm12`, seeds 1-3.
- DINOv2-L lc: `dino_list_infer --list p1_samples/laion1_<stream>.npz --name laion_c_i1/<stream>`, no `--ref`.

Replacement of the 3060 metric/hash gate (`laion_ref/P1` has no intensity-1 counterpart):
- (i) order gate: each list's sha256 equals `laion1_LISTS.json`; build_p1's reference check is fed a list-derived
  reference (sample_id_sha256 of the list itself, marked as such), and after the build every domain's cached `samples.npz`
  has paths, labels and batch_idx identical to the list (`LAION1_P1/I1_ORDER_GATE_<stream>.json`). Failure = BLOCKED.
- (ii) the unchanged harness gate of run_sm8 / run_sm12: A0 seed 1 reproduces the cache logits and routing mask bitwise in
  a 3-batch smoke (tag `i1smoke`), and every arm's batch-0 bootstrap matches the cache.
- The harness refuses a smoke-built P1 manifest, so the smoke P1 build is the full Places365 intensity-1 cache (6 domains,
  the same build stage 3c needs); harness and DINOv2 smokes use Places365 domain 0 only.

Everything else is identical to PROTOCOL_LAION and to the intensity-3 runs: checkpoint, P1 preprocessing, transported source
statistics (A1), DOCO hyper-parameters, batch 64, drop_last, decision rules D1-D3 and the analysis code.
