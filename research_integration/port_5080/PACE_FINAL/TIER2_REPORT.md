# PACE final, tier 2 (exploratory, seed 1, ImageNet-C)

Label: exploratory, 1 seed; no confirmatory claim (frozen_config.yaml `budget`). CI95 = cluster bootstrap over the 6 OOD
streams (B 10000). Evaluation: `pace_final/tier2_eval.py`; GPU chain: `pace_tier2.sh` (2026-11-27 17:17 to 2026-11-28 04:07,
no GPU sharing logged). Gates: every P1 build COMPLETE (archived runtime count / parity gates), PO_LR batch 0 (logits, routing)
== the new P1 cache, 15/15 domains, for all 18 stream x experiment cells. Cross-check: r 0.50 / S0 rows reproduce E2 A000 / A100 /
A110, E4 P2 and E2 A111 (PACE) seed 1 exactly (72.71 / 73.48 / 74.21 / 73.87 / 77.57).

## E5A unknown ratio (fixed ratio over the stream)

Lists: native DOCO mixture (`e5_lists.py`, gates G1-G4 reproduce the recorded r 0.5 lists on 90/90 domains). r 0.10: 4952 known
+ 552 unknown (86 batches); r 0.25: 4992 + 1664 (104); r 0.50 = main runs (4992 + 4992); r 0 = closed-set Part 1 (4992 known,
one stream; AUROC / H N/A). No DINO logits exist for the new lists: F / K2 rows only.

| r | system | ACC | AUROC | H | routed precision | known recall |
|---|---|---|---|---|---|---|
| 0 | DOCO / F / F+K2 all / F+K2 routed | 64.93 / 65.44 / 65.60 / 65.53 | N/A | N/A | 100 | 56.4-56.6 |
| 0.10 | DOCO | 64.67 | 80.43 | 71.31 | 95.8 | 58.4 |
| 0.10 | F | 65.60 | 79.79 | 71.67 | 96.0 | 58.8 |
| 0.10 | F+K2 routed-known | 65.67 | 80.42 | 71.98 | | |
| 0.10 | F+K2 all-target | 65.74 | 81.42 | 72.41 | | |
| 0.25 | DOCO | 65.66 | 82.21 | 72.65 | 88.2 | 63.0 |
| 0.25 | F | 66.30 | 81.59 | 72.78 | 88.3 | 62.4 |
| 0.25 | F+K2 routed-known | 66.33 | 82.32 | 73.11 | | |
| 0.25 | F+K2 all-target | 66.38 | 83.51 | 73.61 | | |
| 0.50 | DOCO | 64.95 | 83.60 | 72.71 | 70.4 | 67.8 |
| 0.50 | F | 66.20 | 83.53 | 73.48 | 70.5 | 68.0 |
| 0.50 | F+K2 routed-known | 66.25 | 84.38 | 73.87 | | |
| 0.50 | F+K2 all-target | 66.27 | 85.22 | 74.21 | | |

Paired dH (CI95): F+K2 all - routed-known +0.43 [0.19, 0.64] / +0.51 [0.24, 0.78] / +0.34 [0.19, 0.51] at r 0.10 / 0.25 / 0.50;
F+K2 all - F +0.74 / +0.83 / +0.73 (all CI > 0); F - DOCO +0.36 [0.10, 0.60] / +0.12 [-0.15, 0.40] / +0.77 [0.12, 1.30].
Reading: the all-target K2 gain does not shrink at low unknown ratio (it is not an artefact of a 50% unknown mixture), and
all-target moments beat routed-known moments at every ratio. F's own H gain over DOCO is not monotone in r (CI covers 0 at
r 0.25). Figure F6.

## E10 continual order (S1 = reversed official order vs S0 = official)

Each domain keeps its official sample list and loader order (DINO logits reused, labels checked).

| system | H S0 | H S1 | S1 - S0 dH (CI95) |
|---|---|---|---|
| DOCO | 72.71 | 72.73 | +0.01 [-0.39, 0.46] |
| F | 73.48 | 73.55 | +0.07 [-0.21, 0.33] |
| F+K2 | 74.21 | 74.27 | +0.06 [-0.20, 0.32] |
| PACE (F+K2+DINO) | 77.57 | 77.67 | +0.10 [-0.05, 0.27] |

PACE - DOCO dH: S0 +4.85 [4.36, 5.44], S1 +4.94 [4.56, 5.33]; PACE - F+K2: +3.35 / +3.40. Reading: no order effect for any
system (all CIs cover 0), and the system ranking is unchanged under the reversed order. Per-position rows:
`10_continual/e10_by_position.csv`.

Not computed (tier 2 budget / data): E5A source-target discrepancy and calibration A/c, E5B, E10 S2, seeds 2-3, LAION-C,
TRIADE rows (no PO_LR_ALL runs).

## E5A r 0.75 / 0.90 (amendment A7)

Amendment A7 (PART 7, committed `02c489d` before any r > 0.5 list or run): r 0.75 / 0.90 under the locked E5.rule_gt_0_5,
seed 1, 6 IN-C streams, arms A0 and PO_LR, no DINO. Label: exploratory, seed 1, non-native (known reduced, unknown fixed 5000).
Lists: ID = prefix of the r 0.50 ID list, OOD set = the r 0.50 OOD set (gate G5 PASS, plus G1-G4, 6/6 streams; every OOD
source has >= 5000 unique images, so no stream used fewer). Actual N per domain after drop_last:

| r | NUM_ID | NUM_OOD | N kept | known | unknown | batches | unknown fraction |
|---|---|---|---|---|---|---|---|
| 0.75 | 1666 | 5000 | 6656 | 1664 | 4992 | 104 | 0.750 |
| 0.90 | 555 | 5000 | 5504 | 551 | 4953 | 86 | 0.900 |

GPU 2026-11-30 09:30-16:37 (idle GPU, never shared): GPU smoke (places365 domain 0, both ratios) PASS; 12/12 stream-ratio
cells COMPLETE (15/15 domains) with PO_LR batch 0 == new P1 cache; none BLOCKED. Rows r 0 / 0.10 / 0.25 / 0.50 of
`e5a_per_domain.csv` / `e5a_summary.csv` are bit-identical to the previous version (checked before commit).

| r | system | ACC | AUROC | H |
|---|---|---|---|---|
| 0.75 | DOCO | 61.80 | 81.47 | 69.73 |
| 0.75 | F | 65.06 | 83.21 | 72.61 |
| 0.75 | F+K2 routed-known | 65.15 | 84.37 | 73.15 |
| 0.75 | F+K2 all-target | 65.16 | 84.74 | 73.30 |
| 0.90 | DOCO | 59.29 | 79.80 | 67.51 |
| 0.90 | F | 62.91 | 82.34 | 70.85 |
| 0.90 | F+K2 routed-known | 62.99 | 83.71 | 71.46 |
| 0.90 | F+K2 all-target | 63.05 | 83.82 | 71.53 |

Paired dH (CI95), r 0.75 / 0.90: F+K2 all - routed-known +0.15 [0.06, 0.25] / +0.07 [-0.12, 0.27]; F+K2 all - F
+0.68 [0.42, 0.94] / +0.67 [0.42, 0.96]; F - DOCO +2.88 [1.48, 5.33] / +3.35 [2.21, 4.58]; F+K2 all - DOCO
+3.56 [2.30, 5.74] / +4.02 [3.03, 5.09].

Descriptive (`e5a_high_k2_fallback.csv`): routed-known K2 effective N per batch 24-32 (r 0.75) and 25-31 (r 0.90), with 0
fallback batches, although only ~16 / ~6 known images per batch exist. Routing at high r admits many unknowns (route precision
41.5 % at r 0.75, 17.2 % at r 0.90), so the "routed-known" moments are mostly unknown samples there. This is a finding about
DOCO routing at high unknown fractions, not a bug.

ACC at r > 0.5 is computed over 1664 / 551 known images per domain, a subset of the r <= 0.5 known set, so ACC across the
r = 0.5 boundary is not fully comparable; AUROC and H are more comparable. Reading (seed 1, exploratory): the all-target K2
gain over F stays about the same at r 0.75 / 0.90 (+0.68 / +0.67) as at r <= 0.5 (+0.73 to +0.83); the all-target advantage
over routed-known shrinks at high r (CI covers 0 at r 0.90); DOCO loses more than F at high r, so F - DOCO grows. Figure F6
(hollow markers = non-native r > 0.5).

## E5A full PACE (A8)

Amendment A8 (PART 8): S1 = A101 F+DINOv2, S2 = A111 PACE on the E5A lists; same PO_LR trajectory and DINOv2-L logits, K2 the
only difference. IN-C, seed 1, exploratory; CI95 = cluster bootstrap over the 6 OOD streams (B 10000); no p-value claim.
Gates (D1, S0, S1-parity, S2-parity) all PASS (`05_unknown_ratio/full_pace/validation_report.md`). The last column is copied
from `e5a_summary.csv` (ViT-only, F+K2 all-target − F); the two K2 effects are shown side by side, never merged.

| r | F+DINO ACC | F+DINO AUROC | F+DINO H | PACE ACC | PACE AUROC | PACE H | ΔH [CI95] | ΔH ViT-only (F+K2 − F) [CI95] |
|---|---|---|---|---|---|---|---|---|
| 0 (closed) | 70.15 | N/A | N/A | 70.19 | N/A | N/A | N/A (ΔACC +0.04) | N/A (ΔACC +0.16) |
| 0.10 | 70.22 | 83.97 | 76.19 | 70.26 | 84.74 | 76.52 | +0.33 [0.27, 0.40] | +0.74 [0.61, 0.85] |
| 0.25 | 70.64 | 84.73 | 76.73 | 70.68 | 85.63 | 77.13 | +0.40 [0.30, 0.50] | +0.83 [0.59, 1.06] |
| 0.50 | 70.66 | 85.76 | 77.16 | 70.75 | 86.58 | 77.57 | +0.41 [0.34, 0.48] | +0.73 [0.48, 0.94] |
| 0.75 / 0.90 | pending | | | | | | | PART 7 not run on this machine |

ΔAUROC (S2 − S1) +0.77 [0.58, 0.93] / +0.90 [0.64, 1.19] / +0.82 [0.55, 1.04]; ΔACC +0.04 / +0.04 / +0.10 (all CI > 0) at
r 0.10 / 0.25 / 0.50. Routing is identical for S1 and S2 (same trajectory). Cost scaled from B0 (idle GPU): 91.8 / 111.0 /
166.5 s per domain at r 0.10 / 0.25 / 0.50 for both; K2 adds 0.10 / 0.12 / 0.18 s CPU per domain; peak VRAM 14.50 GiB parallel,
9.17 GiB sequential (`runtime_memory_summary.csv`). Figure `05_unknown_ratio/full_pace/F6b_e5a_k2_delta.{pdf,png}`.

Analysis (seed 1, exploratory):
1. K2 improves H at every native r: ΔH > 0 with CI > 0 at r 0.10 / 0.25 / 0.50, positive in 18/18 stream-ratio cells and in
   89 / 88 / 85 of 90 domains.
2. ΔH(r) rises slightly from r 0.10 (+0.33) to 0.25 / 0.50 (+0.40 / +0.41), but the CIs overlap; there is no evidence of a
   trend, and monotonicity cannot be claimed from three points and one seed.
3. With DINOv2 the K2 gain is about half the ViT-only gain at every r (0.45x / 0.48x / 0.56x). At r 0.50 the difference is
   0.41 − 0.73 = −0.32 H, in line with the factorial K2xD interaction on IN-C (−0.26 H in T4); the reduction is stable across r.
4. Yes, DINOv2 shrinks K2's contribution, and it is through AUROC: ΔAUROC drops from +1.64 / +1.92 / +1.69 (ViT-only) to
   +0.77 / +0.90 / +0.82, while ΔACC is small in both settings (+0.04 to +0.10 vs +0.07 to +0.14). DINOv2's own energy already
   supplies much of the detection signal that K2 adds on the ViT branch.
5. r <= 0.5: ACC does not degrade with r (F+DINO 70.22 / 70.64 / 70.66, PACE 70.26 / 70.68 / 70.75; closed set 70.15 / 70.19).
   The known sets at r 0.10 / 0.25 / 0.50 are nearly the same images (4952 / 4992 / 4992 known per domain) so this is close
   to like-for-like. r > 0.5: not available (PART 7); when added, ACC there uses a smaller, different known set and must not be
   compared across the 0.5 boundary.
6. At r > 0.5 the populations are non-native (known reduced, unknown fixed at 5000, rule_gt_0_5), so the batches, routing
   and adaptation trajectory differ from the official protocol; ΔH there is a sensitivity reading only, plotted with hollow
   markers, and cannot be pooled with r <= 0.5 or with Table V.
7. More seeds: recommended (seeds 2-3 at r 0.10 / 0.25, and r 0.75 / 0.90 after PART 7) because the CI is over streams only,
   not over seeds. Not run: tier 3, needs a new decision.

## PART 11 (A11): online PACE vs replay — STOPPED at A (ON-R failed, §E)

Amendment A11 (`experiment_config.yaml`, `ef278ab`) and the PREREG_ONLINE copy were committed before any number. Textures
seed 1, 15 domains, online in one process (frozen harness PO_LR → K2 → DINOv2-L batch 64 → LOGP + RunningZ). Details:
`13_online/ONLINE_CHECK.md`.

- **ON-R: FAIL.** **ON-N: FAIL** (fused argmax 96.54 % < 99.9 %). By §E the whole PART 11 stops: A3 cost, A4, B (Fig 2(b))
  and C (ρ/δ sensitivity) were not run. Whether the paper may keep the replay numbers is the researcher's decision; the
  evidence below shows the replay itself is not the problem.
- Source 1, **DINOv2 batch 64 vs 128** (domain 00, batch 0): at batch 128 the in-process forward equals the cache
  bitwise; at batch 64, fp32 |Δ| ≤ 2.1e-5. That is > 1 fp16 ulp on near-zero logits (43,171 of 149.76 M elements; never on
  |x| ≥ 1), so the approved ≤ 1-ulp exception does not apply literally.
- Source 2, **ViT routing**, domain 10 batch 2: one sample flips DOCO's KMeans admission, and the PO_LR trajectory
  diverges for domains 10-14. The plain frozen harness (no online code), started from the byte-identical stored domain-09
  boundary, reproduces the online run, not the stored 2026-11-23 run. The thread count does not matter. So the stored
  trajectory is not bitwise reproducible today from domain 10 on; the cause (environment change or image bytes) could not
  be isolated (`/mnt/data_recovery` not mounted).
- Domains 00-09 (identical ViT trajectory): ON-R K2 logits ≤ 7.1e-15, metric differences 0.0000 pp, argmax ≥ 99.99 %;
  ON-N ≤ 0.02 pp. Stream H (15 domains): replay 78.099, ON-R 78.091, ON-N 78.089.
- Cost table: not measured (A3 not run); the paper's summed-component table stands unreplaced. Fig 2(b) and the
  sensitivity sentence: not produced. Only the B membership check ran (CPU, no numbers): 1,890 r 0.75/0.90 ids are absent
  from the r 0.50 DINOv2 cache (`14_ratio_full/dino_reuse_manifest.csv`).
- **Closure (researcher decision 2026-12-08, `amendment_A11_closure_2026_12_08`):** the FAIL stands literally. Paper
  sentence: the replay matches the online evaluation within 0.01 H-score points on the tested stream (Textures seed 1,
  stream mean). No trajectory rerun (the ≤ 0.02 pp effect is accepted). A3/A4/B/C not run; PART 11 closed.
- **A3/A4 online cost (researcher decision 2026-12-08, outside §E, `8e474d2`):** Textures domain 01, ViT and DINOv2 in one GPU
  process, 3 repeats. Peak allocated: DOCO+P1 3.687, PACE ViT-only 3.688, DOCO+DINOv2 4.840, PACE full 4.840 GiB (std 0).
  Peak reserved: 4.570 / 4.531 / 5.574 / 5.922 GiB. GPU compute per domain: 65.7 / 67.9 / 128.3 / 130.9 s.
  PACE ViT-only vs DOCO+P1 = +1.09 MiB allocated: the PersistentAdamW state (~49 KiB) plus within-trajectory spread. The
  peak follows the number of admitted samples (≈ 78 MiB each, in the `forward_and_adapt` backward). The paper's
  9.17 vs 7.35 GiB is a reserved-maximum artefact over different run sets. No accumulating tensor (growth 0 MiB).
  Details: `13_online/ONLINE_CHECK.md`, `13_online/cost_online.csv`.
