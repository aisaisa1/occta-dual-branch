# E3 + audit R: result (2026-11-21; 5080 seed 1, dev; DB1_REJECTED_AUDIT.txt and DB1_E3_DIAG.txt, setup-5080 e2f02ff)

## A. Preregistered (E3R_ANALYSIS_PLAN.md, thresholds unchanged)
| Q | Criterion | Value (dev) | Outcome |
|---|---|---|---|
| Q1 | XD alone - PO_LR >= +1.0 | XD05 +0.80, XD10 +0.60 | FAIL |
| Q2 | (VRDD-E3+DINO) - (DOCO+DINO) >= +1.0 ACC and H | XD05 +0.43 / +0.52 (D1: +0.16 / +0.36) | not substantive |
| Q3 | gain on PO_LR-rejected >= gain on admitted, > 0 | XD05 +1.96 vs +0.11; XD10 +1.58 vs -0.02 | reaches rejected knowns |
| Q4a | either-correct on rejected < 50% | 55.4% | not representation |
| Q4b | DINO >= branch + 10 pp on rejected; pool unk <= 10%, lab >= 80%, cover >= 20% | +2.6 pp; 26.1% / 78.2% / 19.6%; no grid point meets all three | not routing; XD_REJ not a candidate |
| Q4c | gains on admitted, own-pool label acc high, Q1 fails or XD10 < XD05 | +0.11, 86.4%, Q1 fails, XD10 < XD05 | letter met for XD05 |

**Q4 recorded as UNDETERMINED.** The letter of (c) is met (only barely: +0.11 on admitted; XD10 -0.02), but (c) describes "learns on the
supervised samples without transferring", while Q3 shows the opposite (the gain lands almost entirely on rejected knowns). Per the plan
("if none applies cleanly, report undetermined") the label is not forced.

## B. Exploratory (not preregistered; one seed, dev)
1. **Reconstruction is exact:** the selected set reconstructed as used & fused z > 0 matches xd_stats in 100% of steps; the flip rate
   from saved logits equals the logged one (7.7 vs 7.7), so the pseudo-label accuracy estimate (86.4% on known selected) is reliable.
2. **Contamination of the E3 supervision:** 25.4% of the selected samples are unknown (Places 15.2%, SSB-Hard 35.5%); they receive a
   CE target to a known class. Cross-stream pattern is consistent (SSB-Hard: more contamination, smaller gain +0.49 vs Places +1.12)
   and XD10 < XD05 is consistent with it; per-domain correlations are weak (corr(dACC, unknown%) -0.30 / +0.01). Suggestive, not shown.
3. **Mostly absorption, high churn:** XD05 rescues 3.96% and harms 3.15% of knowns (net +0.81, 7.1% of knowns change correctness).
   Of the rescued, 52.9% are samples DINO already gets right (base rate P(DINO right | PO_LR wrong) is about 27% from A/B); of the
   net gain, about +0.55 is on DINO-right samples (redundant with LOGP fusion) and about +0.25 on DINO-wrong ones. This matches
   +0.80 alone -> +0.27 fused.
4. **Complementarity decreases slightly:** error phi with DINO 0.512 -> 0.516, disagreement 39.55 -> 38.96, both-wrong 24.64 -> 24.35.
   The student moves towards DINO.
5. **Rejected knowns are hard for both models:** 44.6% are wrong for both; DINO top-1 41.0 vs PO_LR 38.4; true-class median rank
   1.2-1.4 for the branch (often second choice), so they are near misses rather than unknown-looking.
6. Not assessable: gradient conflict (no gradients/checkpoints stored).

## C. Decision
- XD_REJ: **no** (Q4b fails on every grid point).
- E2: **no** for now (Q4a: not representation-limited by the preregistered criterion; expensive; no evidence it escapes absorption).
- Update correction: **one** experiment at most, testing the only concrete defect (B2), with a hard stop rule:
  **E3C** = PO_LR_XD05 with selection fused z > 1.0 instead of z > 0 (single value, no grid; fewer unknown targets), dev seed 1.
  Gates unchanged (alone >= +1.0 vs PO_LR; fused >= +1.0 ACC and H vs DOCO+DINO). Expected outcome (stated before running): the
  student may reach about +1.0, the fused primary gate is unlikely because of B3.
  **Stop rule:** if E3C fails the primary gate, the dual-backbone line is STOPPED as a main-method route and reported as a negative
  result (E1, A/B, E4, E5, E3, E3C). No further DINO variants.
- Not started: E3C needs the user's approval and a frozen amendment before any GPU use.
