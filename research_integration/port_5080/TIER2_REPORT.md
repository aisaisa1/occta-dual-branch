
## R1 / RTL dev on RTX 5080 (amendment RTL-A1), 2026-12-08

Parity gate PASS (arms T and P reproduce TABLES_PART2_5080 table1 avg ACC/AUROC/H, max |Δ| 2.8e-14). Dev (IN-C, 90 units):
R1-TRIADE (T-R) − T = +0.05 H, 66/90 wins → **NO-GO**; R1-PACE (P-R) − P = +0.25 H, 83/90 wins (Wilcoxon p 2.8e-12) →
**NO-GO** (frozen criterion ≥ +0.30 H with ≥ 60/90 wins; not moved). LAION-C stage not run (no dev-GO system).
Files: `strong_method/logs/pilot_rtl_dev_5080.{md,json,stdout}`.
