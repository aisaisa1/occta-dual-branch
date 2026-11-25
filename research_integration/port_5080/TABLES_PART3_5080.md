# Bagian 3: Tabel 3 closed-set lengkap (RTX 5080, seed 1–3)

Dihasilkan oleh research_integration/port_5080/tables_part3.py (mengimpor tables_part2.py). Semua angka dari satu mesin. Sel = rata-rata domain per seed, lalu rata-rata 3 seed (std antar-seed di JSON). Avg. = rata-rata lima kolom. Di closed-set TRIADE = F (cabang deteksi tidak dipakai). **Tebal** = terbaik, <u>garis bawah</u> = kedua.

## Table 3. Accuracy (%) under the closed-set setting

| Method | IN-C | IN-A | IN-R | IN-Sketch | IN-L | Avg. |
|---|---|---|---|---|---|---|
| DOCO+P1 | 65.00 | 40.03 | 35.24 | 27.60 | 24.28 | 38.43 |
| DINOv2-L | 62.23 | **52.20** | **57.02** | **59.24** | 18.70 | 49.88 |
| F | 65.58 | 40.14 | 36.08 | 28.49 | 26.52 | 39.36 |
| F+K2 | 65.73 | 40.21 | 36.71 | 28.89 | 26.69 | 39.65 |
| DOCO+DINOv2 | 70.22 | 51.37 | 53.51 | 55.55 | 26.92 | 51.51 |
| F+DINOv2 | <u>70.28</u> | 51.25 | 54.70 | 56.36 | <u>28.16</u> | <u>52.15</u> |
| F+K2+DINOv2 (PACE) | **70.33** | <u>51.67</u> | <u>55.89</u> | <u>57.31</u> | **28.28** | **52.69** |

Domain per kolom: IN-C 15 korupsi (severity 5, 9.984 sampel/domain, Bagian 1); IN-A, IN-R, IN-Sketch 1 domain × 5.000 (79 batch, batch terakhir 8; amandemen P3A-1); IN-L 6 korupsi LAION-C intensity 3 × 4.992 (78 batch, drop_last native).

**Gate 4 (parity IN-C vs TABLES_PART2_5080.json):** 7 sel, max |selisih| = 0.0000 -> PASS

## Sanity (hanya dilaporkan)

DOCO+P1 vs Source (seed 1, rata-rata domain):

| Kolom | Source ACC | DOCO+P1 ACC | Δ |
|---|---|---|---|
| IN-A | 39.90 | 39.58 | -0.32 |
| IN-R | 33.96 | 34.78 | +0.82 |
| IN-Sketch | 26.28 | 27.50 | +1.22 |
| IN-L | 6.55 | 21.85 | +15.30 |

Uji berpasangan per kolom (unit = seed × domain; p Wilcoxon hanya deskriptif, unit sedikit):

| Kolom | Perbandingan | ΔACC | menang | n | p |
|---|---|---|---|---|---|
| IN-C | PACE − DOCO+DINOv2 | +0.11 | 29/45 | 45 | 0.088 |
| IN-C | PACE − DOCO+P1 | +5.33 | 42/45 | 45 | 1.6e-08 |
| IN-A | PACE − DOCO+DINOv2 | +0.30 | 3/3 | 3 | 0.25 |
| IN-A | PACE − DOCO+P1 | +11.64 | 3/3 | 3 | 0.25 |
| IN-R | PACE − DOCO+DINOv2 | +2.38 | 3/3 | 3 | 0.25 |
| IN-R | PACE − DOCO+P1 | +20.65 | 3/3 | 3 | 0.25 |
| IN-Sketch | PACE − DOCO+DINOv2 | +1.75 | 3/3 | 3 | 0.25 |
| IN-Sketch | PACE − DOCO+P1 | +29.71 | 3/3 | 3 | 0.25 |
| IN-L | PACE − DOCO+DINOv2 | +1.36 | 16/18 | 18 | 0.0014 |
| IN-L | PACE − DOCO+P1 | +4.00 | 9/18 | 18 | 0.39 |
