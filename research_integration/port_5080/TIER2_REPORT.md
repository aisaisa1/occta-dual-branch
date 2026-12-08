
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
