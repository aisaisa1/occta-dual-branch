# PROTOCOL SM13: TRIADE with ML-late class branch (TRIADE-MLL2)

Frozen 2026-12-09, committed before any number of this study was computed. Amendment ID on the 5080: A13.
5080 numbers only; no 3060 data. No threshold below is moved after any number is seen.

## Motivation (from earlier, already-reported results)
- Seven label-free post-hoc layers on fixed TRIADE logits failed their frozen rules (C1, C2, C3, CK2, AGR, DET3, RTL):
  post-hoc enhancement of TRIADE is treated as saturated.
- The only adaptation-level change that passed a frozen screen since PO_LR is SM12 PO_LR_MLL2 (PART 12, A12, b1b1d00):
  Places365 seed 1, dACC +0.91 (11/15 domains), PACE H 77.77 vs 76.90.
- TRIADE+DINOv2+K2 (tables_part2.py:7-8, 105-117) = class from K2(PO_LR) fused with DINOv2 (same as PACE),
  unknown score Z(lse K2(PO_LR_ALL)) + Z(lse DINOv2) with its own K2 state. Its class branch is the PO_LR branch.

## Systems (everything except the named branch is the frozen tables_part2 code path)
- T     = TRIADE+DINOv2+K2 as in tables_part2.py (reference).
- T-M1  = T with PO_LR replaced by PO_LR_MLL2 in the class branch only; PO_LR_ALL, K2, DINOv2, fusion, RunningZ unchanged.
- T-M2  = T-M1 and PO_LR_ALL replaced by PO_LR_ALL_MLL2 (new GPU arm; stage 2 only, see below).

## Stage 1 (CPU, existing 5080 logits): Places365 (dev), seed 1, IN-C sev 5, 15 domains, r 0.50
Gates (any failure -> BLOCKED, no verdict read):
- G1: T recomputed here == tables_part2 stream/seed row 'TRIADE+DINOv2+K2' for places365 seed 1, |d| <= 1e-9 per domain.
- G2: PACE with PO_LR_MLL2 recomputed here == the PART 12 sm12_analyze PACE row for MLL2 (|d| <= 1e-9).
- G3: labels and sample order of PO_LR_MLL2, PO_LR_ALL and the DINOv2 cache identical per domain.
Rule, T-M1 vs T (unit = domain, 15 units):
- GO iff (a) mean dH >= +0.30, (b) dH > 0 in >= 10/15 domains, (c) no domain dH < -1.00.
- Reported regardless: dACC, dAUROC, dH per domain; T-M1 vs PACE-MLL2 (descriptive).
Expectation stated now: ACC of T-M1 equals ACC of PACE-MLL2 by construction (same class branch); only H can differ.

## Stage 2 (GPU, only after stage-1 GO AND explicit researcher authorisation)
Runs (native harness run_sm12.py, same arm, no retuning):
- PO_LR_MLL2 on IN-C streams textures, inaturalist, sun, ssb_hard, ninco (seeds 1-3) and places365 (seeds 2-3);
  LAION-C intensity 3, 6 streams, seeds 1-3.
- PO_LR_ALL_MLL2 is NOT run in stage 2; T-M2 needs a separate amendment.
Confirmation rule, T-M1 vs T:
- IN-C confirmatory = 5 streams x 15 domains x seeds 1-3 (Places365 excluded as dev); unit = (stream, domain), seed mean,
  75 units. CONFIRMED-IN-C iff mean dH > 0 and CI95 lower bound > 0 (cluster bootstrap over the 15 stream-seed
  clusters, B 10000, seed 0), with >= 45/75 wins.
- LAION-C (36 units, seed mean): NO-HARM iff mean dH >= -0.10 and no stream mean dH < -0.50.
- Claim "TRIADE-MLL2 improves TRIADE" iff CONFIRMED-IN-C and NO-HARM. Otherwise reported as not confirmed;
  TRIADE stays as is.
- Paper numbers are not changed by this study unless the claim holds; if it holds, the change is a separate decision.

## Outputs
PACE_FINAL/16_triade_mll2/ (13-15 are taken by PART 11):
STAGE1.md, stage1_per_domain.csv, gates.json; after stage 2: STAGE2.md, stage2_per_domain.csv, verdict.json.
