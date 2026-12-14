# Bagian 4: uji A2, persistensi optimizer × learning rate (RTX 5080)

Dihasilkan oleh research_integration/port_5080/tables_part4.py (mengimpor tables_part2.py). Spec: PILOT_PACE_ABL.md A2 + amandemen A2-1 dan A2-2 (grid E3 {1, 2, 4, 6.5, 8, 10}). Semua angka dari satu mesin. Bootstrap selalu lr native; s = pengali lr langkah refine.

## Tabel dev (Places365, seed 1, 15 domain, F saja): ACC / AUROC / H

| O | s=1 | s=2 | s=4 | s=6.5 | s=8 | s=10 |
|---|---|---|---|---|---|---|
| reset | 65.48 / 82.35 / 72.82 | 66.10 / 81.63 / 72.94 | 67.18 / 81.84 / 73.66 | **67.17 / 81.89 / 73.70** | 66.84 / 80.85 / 73.05 | 66.64 / 78.42 / 71.93 |
| persistent | 63.96 / 79.65 / 70.77 | 65.44 / 80.25 / 71.95 | 66.01 / 80.80 / 72.54 | 66.09 / 80.00 / 72.23 | **66.79 / 80.24 / 72.77** | 66.67 / 80.12 / 72.65 |

s*_reset = 6.5 (RS65), s*_persistent = 8.0 (PS80) (argmax mean H; seri -> s lebih kecil). Interaksi H (deskriptif): (PS20 - RS20) - (PS10 - RS10) = +1.05; (PS40 - RS40) - (PS10 - RS10) = +0.93; (PS65 - RS65) - (PS10 - RS10) = +0.58; (PS80 - RS80) - (PS10 - RS10) = +1.77; (PS100 - RS100) - (PS10 - RS10) = +2.76

## Tabel test, F saja (5 stream, seed 1–3)

| Baris | Texture–C ACC | Texture–C AUC | Texture–C H | iNatur.–C ACC | iNatur.–C AUC | iNatur.–C H | SUN–C ACC | SUN–C AUC | SUN–C H | SSB-H.–C ACC | SSB-H.–C AUC | SSB-H.–C H | NINCO–C ACC | NINCO–C AUC | NINCO–C H | Avg. ACC | Avg. AUC | Avg. H |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| reset @ s=6.5 (RS65) | 66.37 | 84.97 | 74.39 | 66.62 | 97.00 | 78.83 | 66.49 | 93.73 | 77.65 | 67.02 | 66.21 | 66.59 | 66.72 | 78.26 | 71.96 | 66.65 | 84.03 | 73.89 |
| persistent @ s=8 (PS80) | 66.28 | 85.71 | 74.63 | 66.12 | 97.18 | 78.50 | 66.62 | 92.82 | 77.40 | 66.75 | 67.48 | 67.07 | 67.04 | 79.37 | 72.61 | 66.56 | 84.51 | 74.04 |
| ref. RS10 = DOCO+P1 | 64.89 | 85.37 | 73.62 | 64.92 | 96.76 | 77.50 | 65.06 | 92.34 | 76.16 | 65.00 | 65.99 | 65.43 | 64.83 | 79.35 | 71.27 | 64.94 | 83.96 | 72.80 |
| ref. PS65 = F (PO_LR) | 65.92 | 84.94 | 74.11 | 66.35 | 97.06 | 78.65 | 66.04 | 92.45 | 76.87 | 66.34 | 67.13 | 66.68 | 66.65 | 78.90 | 72.20 | 66.26 | 84.10 | 73.70 |

## Tabel test, konfigurasi PACE (K2 + DINOv2) (5 stream, seed 1–3)

| Baris | Texture–C ACC | Texture–C AUC | Texture–C H | iNatur.–C ACC | iNatur.–C AUC | iNatur.–C H | SUN–C ACC | SUN–C AUC | SUN–C H | SSB-H.–C ACC | SSB-H.–C AUC | SSB-H.–C H | NINCO–C ACC | NINCO–C AUC | NINCO–C H | Avg. ACC | Avg. AUC | Avg. H |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| reset @ s=6.5 (RS65) | 70.80 | 88.03 | 78.39 | 71.17 | 97.89 | 82.26 | 71.02 | 94.40 | 80.90 | 71.05 | 70.63 | 70.82 | 71.14 | 82.95 | 76.53 | 71.04 | 86.78 | 77.78 |
| persistent @ s=8 (PS80) | 70.64 | 88.24 | 78.36 | 70.87 | 98.04 | 82.09 | 71.12 | 94.17 | 80.87 | 70.93 | 71.46 | 71.16 | 71.20 | 83.64 | 76.86 | 70.95 | 87.11 | 77.87 |
| ref. RS10 = DOCO+P1 | 70.08 | 87.64 | 77.78 | 70.50 | 97.79 | 81.75 | 70.49 | 93.73 | 80.29 | 70.21 | 70.25 | 70.19 | 70.27 | 83.20 | 76.12 | 70.31 | 86.52 | 77.23 |
| ref. PS65 = F (PO_LR) | 70.44 | 87.84 | 78.08 | 71.03 | 98.03 | 82.20 | 70.76 | 93.96 | 80.54 | 70.68 | 71.18 | 70.90 | 71.08 | 83.47 | 76.71 | 70.80 | 86.90 | 77.69 |

## Keputusan A2 (unit = 5 stream × 15 domain = 75, rata-rata seed)

| Konfigurasi | ΔH = H(persistent@s*_p) − H(reset@s*_r) | menang | n | Wilcoxon p | ΔACC | ΔAUC |
|---|---|---|---|---|---|---|
| F | +0.16 | 49/75 | 75 | 2.4e-02 | -0.08 | +0.48 |
| PACE | +0.09 | 47/75 | 75 | 1.0e-02 | -0.08 | +0.33 |

**Verdict A2 (F saja, aturan beku: ΔH ≥ +0.50 dan menang ≥ 50/75):** kriteria tidak terpenuhi: keunggulan F dapat dijelaskan oleh lr (dilaporkan apa adanya) (ΔH +0.16, menang 49/75).

**Gate 5 (parity RS10/PS65 vs TABLES_PART2_5080 table1: DOCO+P1, F, DOCO+K2+DINOv2, F+K2+DINOv2):** 60/60 sel, max |selisih| = 0.0000 -> PASS
