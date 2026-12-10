
## R1 / RTL dev on RTX 5080 (amendment RTL-A1), 2026-12-08

Parity gate PASS (arms T and P reproduce TABLES_PART2_5080 table1 avg ACC/AUROC/H, max |Δ| 2.8e-14). Dev (IN-C, 90 units):
R1-TRIADE (T-R) − T = +0.05 H, 66/90 wins → **NO-GO**; R1-PACE (P-R) − P = +0.25 H, 83/90 wins (Wilcoxon p 2.8e-12) →
**NO-GO** (frozen criterion ≥ +0.30 H with ≥ 60/90 wins; not moved). LAION-C stage not run (no dev-GO system).
Files: `strong_method/logs/pilot_rtl_dev_5080.{md,json,stdout}`.

## PART 12 SM12 screen (A12), Places365 seed 1, 2026-12-08

Gate vs TABLES_PART2 max |Δ| 0.0. Frozen rule (dACC ≥ +0.50 and PACE H ≥ −0.10, unchanged): **PASS**, selected arm
**PO_LR_MLL2** (dACC +0.91 vs PO_LR, 11/15 domains up, min −0.56; PACE F+K2+DINOv2 H 77.77 vs 76.90, +0.87, 15/15 up).
MLL3: dACC +0.31 (8/15 up), PACE H +0.79. Per the queue, no further seed or stream without an amendment
(**decision needed**). Files: `strong_method/SM12_REPORT.json`, `port_5080/sm12/runs/`, `port_5080/logs/sm12_*`; commit b1b1d00.

## PART 11 B (A11), Fig 2(b), 2026-12-08 overnight

Gates P8-parity (540 rows bitwise) and S0 PASS; 1,890 DINOv2 ids newly inferred, 1,092,510 reused. IN-C seed 1,
exploratory, label "replay; PART 11 A ON-R FAIL (literal), replay within 0.01 H per closure amendment".
K2 ΔH CI95 lower bound > 0 at all five ratios for both systems; the effect is smaller with DINOv2 at 5/5 ratios
(r 0.10: PACE full +0.33 vs ViT-only +0.74; r 0.90: +0.36 vs +0.67). r > 0.5 is non-native (A7).
PART 11 C not run (A failed, §E). Files `PACE_FINAL/14_ratio_full/`; commit f6162c9.

## PART 10 (A10), K2 plug-in, B1 + B2 seed 1, 2026-12-09 overnight

Wrapper gate, G-parity, G-head, G-lin, G-score PASS for ostta / eataunient / doco; STAMP BLOCKED from code (G-lin).
IN-C energy ΔH: ostta +2.85 [+0.75, +4.95], eataunient −0.60 [−1.98, +0.65], doco +0.49 [+0.36, +0.61];
LAION-C energy ΔH: +5.29 / +1.07 / +0.38. Native-score ΔH positive for all 6 (method, bench) cells. §6 rule:
**claim G SUPPORTED** (a 2/3, b 3/3, c none). GPU ≈ 6 h (B1 4.4 h, B2 1.8 h). B3 (seeds 2-3) running.
Files `PACE_FINAL/10_k2_plugin/`.

## SM13 (A13, A13-G3) TRIADE-MLL2 stage 2, 2026-12-10

T-M1 = TRIADE+DINOv2+K2 with PO_LR_MLL2 in the class branch (AUROC unchanged by construction). Gates G1 0.0, G3 True.
IN-C (5 streams × 15 domains, seed mean, 75 units): mean ΔH +0.209, CI95 [+0.141, +0.275], wins 51/75 → CONFIRMED-IN-C.
LAION-C (36 units): mean ΔH +1.544, wins 34/36, min stream mean +0.749 (ssb_hard) → NO-HARM.
**Verdict CONFIRMED** (TRIADE-MLL2 improves TRIADE). Places365 dev seeds 1-3 +0.298. GPU ≈ 13 h.
Files `PACE_FINAL/16_triade_mll2/STAGE2.md`, `verdict.json`, `stage2_per_domain.csv`.

## SM14 (A14) TRIADE-DACL screen, Places365 seed 1, 2026-12-10

Gates T0 (16/16), T1 (sha256 recorded), G0 (λ 0 bitwise parity, 1280 rows, ρ finite 19/19), E0 (max |Δ| 0.0) PASS.
DACL1: mean ΔH −0.442, wins 7/15, min −2.80 (noise domains), ΔAUROC −1.11, r(V,A) 0.751 vs T 0.813, ρ 0.612.
DACL10: mean ΔH −8.891, wins 0/15, ΔAUROC −19.30, r(V,A) 0.183, ρ 0.094.
Selected DACL1 (higher H) → **NO-GO**; no confirmation run. GPU ≈ 3.5 h.
Files `PACE_FINAL/17_triade_dacl/SCREEN.md`, `GATES.md`, `verdict.json`, `screen_per_domain.csv`.
