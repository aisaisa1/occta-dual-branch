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
