# PACE final suite (Part 5, RTX 5080): final report

Order run: E0 audit, stage 2 (CPU, from stored logits), tier 1 (GPU: E3, M0, E8 B1, E8 B2 calibration), tier 2 (exploratory:
E5A, E10 S1), tables and figures. Tier 3 was not run (budget decision 2026-11-25). Tables: `FINAL_TABLES.md` (T1-T6,
CSVs in `tables/`). Figures: `figures/` F1-F8 (PDF + PNG). Stage details: `STAGE2_REPORT.md`, `../TIER2_REPORT.md`,
`../00_protocol/implementation_audit.md`, `../00_protocol/frozen_config.yaml` (amendments E8-G1 and B2).

## Confirmatory results (seeds 1-3; Holm over the full primary family)
- **H1a-d: supported.** PACE core beats DOCO: ΔH +1.59 on IN-C and +2.70 on LAION-C. PACE+DINO beats DOCO+DINO: +0.79 and +1.72.
  All four have CI > 0 and p_Holm 0.0013.
- **H2: reversed.** K2 moments from the routed-known population are worse than moments from all target samples
  (−0.28 / −0.13 H) and worse than random matched (−0.25 / −0.09). All-target is the right population. The ORACLE populations
  show the AUROC gain comes from unknowns pulling the moments (P7 best AUROC, P6 worst).
- **H3: not supported.** Persistent optimizer at the dev-selected γ (PS80) vs the reset optimizer at its best γ (RS65): F-only
  ΔH +0.16, CI [−0.18, 0.50], p_Holm 0.77. The F gain is therefore not shown to come from the persistent state rather than the
  larger step. F7: reset AdamW makes constant lr-sized steps that oscillate (consecutive-gradient cos ≈ −0.4); persistent
  takes small adaptive steps (cos ≈ +0.2).
- **H4a/b: supported.** K2 turns more known-unknown pairs right than wrong: net +1.59 % and +0.74 % of pairs.
- **H5a: non-inferior** to TRIADE+K2+DINO on IN-C (+0.07, CI [−0.17, 0.37], margin −0.50) with one prompt, one backward per
  batch and 0.55× its wall time. **H5b: not shown** on LAION-C (−0.18, lower CI −0.502, just past the margin).
  TRIADE's advantage there is AUROC (66.19 vs 64.14).

## Secondary and exploratory results
- **M0 Source-only:** IN-C 55.13 / 70.17 / 61.03 and LAION-C 6.55 / 52.21 / 10.54.
- **E8 B1 (matched backward, seed 1):** M5 PACE+DINO − M7-B1 ΔH +0.41, CI [0.05, 0.81].
- **E8 B2 (matched wall clock): infeasible.**
  - Two TRIADE trajectories with no refinement already cost 226 s/domain, against 207 s/domain for PACE
    (idle-GPU calibration 2026-11-29).
  - No admissible refine rate exists, so B2 was not run.
- **E5A (exploratory):** the all-target K2 gain persists at unknown ratios 0.10 and 0.25 (F+K2 − F +0.74 / +0.83 H). All-target
  beats routed-known at every ratio.
- **E10 (exploratory):** reversing the domain order changes nothing. S1 − S0 ΔH for PACE is +0.10, CI [−0.05, 0.27], and the
  system ranking is unchanged.
- **Stage 2:**
  - E11 shows the default EMA-affine K2 is best.
  - E9 is flat in ρ and eps.
  - E12 shows class fusion carries most of the DINO gain.
  - E7 lists the failure cells: LAION geometric_shapes and IN-C frost/fog with Places.

## Limits
- Few clusters: 5 IN-C and 6 LAION-C streams, so the CIs are coarse.
- H3, E8 B1 and tier 2 use seed 1 only.
- Places365 IN-C is the dev stream.
- Tier 3 was not run: E5A seeds 2-3, E5B, E10 S2 / LAION / seeds 2-3, and E9 γ×ρ outside dev.
