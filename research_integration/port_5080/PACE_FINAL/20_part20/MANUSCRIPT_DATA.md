# Data untuk naskah (diminta 14 Des 2026)

Dibuat oleh `pace_final/part20_manuscript.py` dari CSV per domain yang sudah ter-commit; tidak ada inferensi baru.

**Cara membaca CI.** Cluster bootstrap atas stream (B 10.000), seed di dalam cluster. Near-OOD hanya punya 2 stream, jadi CI near cuma mencerminkan
rentang dua nilai rata-rata stream dan cenderung terlalu sempit untuk selisih; jangan ditulis sebagai bukti signifikansi. CI AUROC absolut lebar karena stream memang
berbeda tingkat kesulitannya; pakai CI selisih (berpasangan) untuk membandingkan arm. IN-C far utama tidak memuat Places365 (stream dev); versi dengan Places365 deskriptif.

## (a) X15: kontrol post-hoc, F (PO_LR), DINOv2 off

Sumber: `29_posthoc_controls/X15_per_domain.csv`. S-ET identik dengan tanpa kalibrasi karena T terpilih = 1,0.

**ImageNet-C, far** (3 stream × 3 seed)

| arm | ACC | AUROC [CI95] | H | ΔAUROC vs tanpa kalibrasi [CI95] menang | K2 − arm, ΔAUROC [CI95] menang |
|---|---|---|---|---|---|
| Tanpa kalibrasi (F, energi) | 66.10 | 91.48 [84.94, 97.06] | 76.54 | – | +1.33 [+0.57, +2.08] 9/9 |
| S-ET (T = 1,0) | 66.10 | 91.48 [84.94, 97.06] | 76.54 | +0.00 [+0.00, +0.00] 0/9 | +1.33 [+0.57, +2.08] 9/9 |
| S-RZ | 66.10 | 91.45 [84.91, 97.04] | 76.53 | -0.03 [-0.03, -0.02] 0/9 | +1.36 [+0.59, +2.12] 9/9 |
| S-BC | 66.14 | 92.74 [86.64, 97.65] | 77.02 | +1.26 [+0.59, +1.69] 9/9 | +0.08 [-0.14, +0.39] 3/9 |
| S-K2 (K2) | 66.15 | 92.82 [87.02, 97.63] | 77.05 | +1.33 [+0.57, +2.08] 9/9 | – |

**ImageNet-C, near** (2 stream × 3 seed)

| arm | ACC | AUROC [CI95] | H | ΔAUROC vs tanpa kalibrasi [CI95] menang | K2 − arm, ΔAUROC [CI95] menang |
|---|---|---|---|---|---|
| Tanpa kalibrasi (F, energi) | 66.50 | 73.02 [67.13, 78.90] | 69.44 | – | +1.97 [+1.95, +2.00] 6/6 |
| S-ET (T = 1,0) | 66.50 | 73.02 [67.13, 78.90] | 69.44 | +0.00 [+0.00, +0.00] 0/6 | +1.97 [+1.95, +2.00] 6/6 |
| S-RZ | 66.50 | 72.98 [67.10, 78.86] | 69.42 | -0.04 [-0.04, -0.03] 0/6 | +2.01 [+1.99, +2.02] 6/6 |
| S-BC | 66.60 | 73.68 [67.58, 79.77] | 69.79 | +0.66 [+0.46, +0.87] 6/6 | +1.31 [+1.08, +1.54] 6/6 |
| S-K2 (K2) | 66.59 | 74.99 [69.12, 80.85] | 70.38 | +1.97 [+1.95, +2.00] 6/6 | – |

**ImageNet-C, far + Places365 (dev)** (4 stream × 3 seed)

| arm | ACC | AUROC [CI95] | H | ΔAUROC vs tanpa kalibrasi [CI95] menang | K2 − arm, ΔAUROC [CI95] menang |
|---|---|---|---|---|---|
| Tanpa kalibrasi (F, energi) | 66.12 | 88.58 [82.41, 94.75] | 75.47 | – | +1.60 [+0.95, +2.24] 12/12 |
| S-ET (T = 1,0) | 66.12 | 88.58 [82.41, 94.75] | 75.47 | +0.00 [+0.00, +0.00] 0/12 | +1.60 [+0.95, +2.24] 12/12 |
| S-RZ | 66.12 | 88.54 [82.36, 94.73] | 75.46 | -0.04 [-0.05, -0.02] 0/12 | +1.64 [+0.98, +2.28] 12/12 |
| S-BC | 66.17 | 89.91 [84.03, 95.79] | 76.00 | +1.33 [+0.83, +1.64] 12/12 | +0.27 [-0.08, +0.62] 6/12 |
| S-K2 (K2) | 66.18 | 90.18 [84.64, 95.71] | 76.11 | +1.60 [+0.95, +2.24] 12/12 | – |

**LAION-C int 3, far** (4 stream × 3 seed)

| arm | ACC | AUROC [CI95] | H | ΔAUROC vs tanpa kalibrasi [CI95] menang | K2 − arm, ΔAUROC [CI95] menang |
|---|---|---|---|---|---|
| Tanpa kalibrasi (F, energi) | 24.11 | 67.14 [64.43, 69.86] | 33.55 | – | +0.64 [+0.29, +0.91] 11/12 |
| S-ET (T = 1,0) | 24.11 | 67.14 [64.43, 69.86] | 33.55 | +0.00 [+0.00, +0.00] 0/12 | +0.64 [+0.29, +0.91] 11/12 |
| S-RZ | 24.11 | 67.12 [64.42, 69.83] | 33.55 | -0.02 [-0.05, +0.01] 4/12 | +0.65 [+0.30, +0.96] 11/12 |
| S-BC | 24.24 | 67.92 [64.73, 71.10] | 33.86 | +0.78 [+0.31, +1.24] 12/12 | -0.14 [-0.66, +0.30] 5/12 |
| S-K2 (K2) | 24.23 | 67.78 [64.88, 70.68] | 33.84 | +0.64 [+0.29, +0.91] 11/12 | – |

**LAION-C int 3, near** (2 stream × 3 seed)

| arm | ACC | AUROC [CI95] | H | ΔAUROC vs tanpa kalibrasi [CI95] menang | K2 − arm, ΔAUROC [CI95] menang |
|---|---|---|---|---|---|
| Tanpa kalibrasi (F, energi) | 25.31 | 55.48 [52.25, 58.71] | 32.03 | – | +0.94 [+0.85, +1.02] 6/6 |
| S-ET (T = 1,0) | 25.31 | 55.48 [52.25, 58.71] | 32.03 | +0.00 [+0.00, +0.00] 0/6 | +0.94 [+0.85, +1.02] 6/6 |
| S-RZ | 25.31 | 55.49 [52.29, 58.70] | 32.02 | +0.01 [-0.01, +0.04] 4/6 | +0.92 [+0.81, +1.03] 6/6 |
| S-BC | 25.45 | 55.87 [52.44, 59.29] | 32.26 | +0.38 [+0.19, +0.58] 6/6 | +0.55 [+0.44, +0.66] 6/6 |
| S-K2 (K2) | 25.43 | 56.42 [53.10, 59.73] | 32.40 | +0.94 [+0.85, +1.02] 6/6 | – |

Status konfirmatori X15-R1 (semua stream): **gagal** di IN-C (p Holm 0,071) dan LAION-C (p 0,65). Selisih near-OOD deskriptif.

## (b) E11: mean-only, std-only, affine

Sumber: `20_part20/X2_per_domain.csv` (sistem ViT-only, populasi P1; parity terhadap `11_calibration` C1/C2 lolos di X0).

**ImageNet-C, far** (3 stream × 3 seed)

| arm | ACC | AUROC [CI95] | H | ΔAUROC vs tanpa kalibrasi [CI95] menang | K2 − arm, ΔAUROC [CI95] menang |
|---|---|---|---|---|---|
| C0 tanpa kalibrasi | 66.10 | 91.48 [84.94, 97.06] | 76.54 | – | +1.33 [+0.57, +2.08] 9/9 |
| C1 mean-only | 66.15 | 92.77 [86.81, 97.66] | 77.03 | +1.29 [+0.60, +1.87] 9/9 | +0.05 [-0.04, +0.21] 3/9 |
| C2 std-only | 66.10 | 91.64 [85.28, 97.19] | 76.60 | +0.16 [+0.01, +0.33] 8/9 | +1.18 [+0.44, +1.75] 9/9 |
| K2 affine | 66.15 | 92.82 [87.02, 97.63] | 77.05 | +1.33 [+0.57, +2.08] 9/9 | – |

**ImageNet-C, near** (2 stream × 3 seed)

| arm | ACC | AUROC [CI95] | H | ΔAUROC vs tanpa kalibrasi [CI95] menang | K2 − arm, ΔAUROC [CI95] menang |
|---|---|---|---|---|---|
| C0 tanpa kalibrasi | 66.50 | 73.02 [67.13, 78.90] | 69.44 | – | +1.97 [+1.95, +2.00] 6/6 |
| C1 mean-only | 66.60 | 73.42 [67.14, 79.69] | 69.66 | +0.40 [+0.01, +0.79] 4/6 | +1.57 [+1.16, +1.98] 6/6 |
| C2 std-only | 66.46 | 74.58 [69.10, 80.05] | 70.14 | +1.56 [+1.15, +1.98] 6/6 | +0.41 [+0.02, +0.80] 5/6 |
| K2 affine | 66.59 | 74.99 [69.12, 80.85] | 70.38 | +1.97 [+1.95, +2.00] 6/6 | – |

**ImageNet-C, far + Places365 (dev)** (4 stream × 3 seed)

| arm | ACC | AUROC [CI95] | H | ΔAUROC vs tanpa kalibrasi [CI95] menang | K2 − arm, ΔAUROC [CI95] menang |
|---|---|---|---|---|---|
| C0 tanpa kalibrasi | 66.12 | 88.58 [82.41, 94.75] | 75.47 | – | +1.60 [+0.95, +2.24] 12/12 |
| C1 mean-only | 66.18 | 90.00 [84.26, 95.75] | 76.04 | +1.42 [+0.91, +1.85] 12/12 | +0.17 [-0.04, +0.41] 6/12 |
| C2 std-only | 66.12 | 88.82 [82.82, 94.82] | 75.56 | +0.24 [+0.07, +0.41] 11/12 | +1.36 [+0.77, +1.82] 12/12 |
| K2 affine | 66.18 | 90.18 [84.64, 95.71] | 76.11 | +1.60 [+0.95, +2.24] 12/12 | – |

**LAION-C int 3, far** (4 stream × 3 seed)

| arm | ACC | AUROC [CI95] | H | ΔAUROC vs tanpa kalibrasi [CI95] menang | K2 − arm, ΔAUROC [CI95] menang |
|---|---|---|---|---|---|
| C0 tanpa kalibrasi | 24.11 | 67.14 [64.43, 69.86] | 33.55 | – | +0.64 [+0.29, +0.91] 11/12 |
| C1 mean-only | 24.24 | 67.70 [64.79, 70.61] | 33.82 | +0.56 [+0.34, +0.85] 12/12 | +0.08 [-0.08, +0.24] 7/12 |
| C2 std-only | 24.11 | 67.18 [64.47, 69.88] | 33.58 | +0.03 [-0.13, +0.20] 6/12 | +0.60 [+0.38, +0.87] 12/12 |
| K2 affine | 24.23 | 67.78 [64.88, 70.68] | 33.84 | +0.64 [+0.29, +0.91] 11/12 | – |

**LAION-C int 3, near** (2 stream × 3 seed)

| arm | ACC | AUROC [CI95] | H | ΔAUROC vs tanpa kalibrasi [CI95] menang | K2 − arm, ΔAUROC [CI95] menang |
|---|---|---|---|---|---|
| C0 tanpa kalibrasi | 25.31 | 55.48 [52.25, 58.71] | 32.03 | – | +0.94 [+0.85, +1.02] 6/6 |
| C1 mean-only | 25.43 | 55.59 [52.15, 59.03] | 32.18 | +0.11 [-0.10, +0.32] 3/6 | +0.83 [+0.70, +0.95] 6/6 |
| C2 std-only | 25.30 | 56.30 [53.20, 59.39] | 32.24 | +0.82 [+0.68, +0.95] 6/6 | +0.12 [-0.10, +0.34] 3/6 |
| K2 affine | 25.43 | 56.42 [53.10, 59.73] | 32.40 | +0.94 [+0.85, +1.02] 6/6 | – |

## (c) X9: biaya (RTX 5080, 1 thread BLAS, Textures domain 01, 9.984 gambar, 3 ulangan)

Sumber: `25_efficiency_rerun/cost_online_blas1_summary.csv`; s/domain LAION-C dan NVML peak ada di `25_efficiency_rerun/TABLE_X9.md`.

| sistem | s/domain (wall harness) | GPU compute s (batch 1–155) | ms/gambar GPU | peak allocated GiB | peak reserved GiB |
|---|---|---|---|---|---|
| DOCO+P1 | 75.3 ± 3.3 | 58.1 ± 0.0 | 5.86 | 3.69 | 4.57 |
| PACE ViT-only | 74.5 ± 0.6 | 59.1 ± 0.0 | 5.96 | 3.69 | 4.53 |
| DOCO+DINOv2 | 156.8 ± 1.5 | 125.4 ± 0.2 | 12.64 | 4.84 | 5.57 |
| PACE penuh | 156.3 ± 1.1 | 126.4 ± 0.1 | 12.74 | 4.84 | 5.92 |

## (d) Closed-set, ACC (%), rata-rata ± std 3 seed — **pakai tabel ini** (R3, Resize 256 + CenterCrop di IN-A/R/Sketch)

Sumber: `closed_r3.json` → `table3_per_seed`; penjelasan `CLOSED_R3.md`; amandemen `amendment_A20_closed_resize`.

| sistem | IN-C | IN-A | IN-R | IN-Sketch | IN-L | **rata-rata 5** | rata-rata per seed (1, 2, 3) |
|---|---|---|---|---|---|---|---|
| DOCO+P1 | 65.00 ± 0.18 | 30.85 ± 0.03 | 44.13 ± 0.77 | 48.75 ± 0.29 | 24.28 ± 2.10 | 42.60 ± 0.63 | 41.88, 43.06, 42.86 |
| PACE ViT-only (F+K2) | 65.73 ± 0.27 | 30.76 ± 0.35 | 45.91 ± 0.22 | 49.73 ± 0.44 | 26.69 ± 1.20 | 43.76 ± 0.32 | 43.49, 43.69, 44.12 |
| DINOv2-only (beku) | 62.23 ± 0.00 | 52.20 ± 0.00 | 57.02 ± 0.00 | 59.24 ± 0.00 | 18.70 ± 0.00 | 49.88 ± 0.00 | 49.88, 49.88, 49.88 |
| DOCO+DINOv2 | 70.22 ± 0.11 | 47.44 ± 0.07 | 54.70 ± 0.30 | 58.89 ± 0.36 | 26.92 ± 0.98 | 51.63 ± 0.24 | 51.39, 51.86, 51.66 |
| PACE penuh | 70.33 ± 0.18 | 47.91 ± 0.16 | 57.09 ± 0.17 | 59.45 ± 0.07 | 28.28 ± 0.70 | 52.61 ± 0.14 | 52.47, 52.62, 52.76 |

PACE penuh tertinggi di IN-C, IN-R, IN-Sketch, IN-L, dan rata-rata. Di IN-A, DINOv2-only lebih tinggi (52.20 vs 47.91). Di IN-R dan IN-Sketch selisih PACE atas DINOv2-only
kecil (+0.07 dan +0.21; 3 seed, 1 domain, tanpa CI), jadi tulis "setara", bukan "lebih baik". DOCO+P1 (42.60) kini dekat dengan makalah DOCO (43.1), tetapi makalah
tidak memakai P1 dan IN-L Source masih berbeda, jadi beri catatan kalau keduanya satu kolom.

### (d-lama) Geometri kode rilis (CenterCrop 224 tanpa Resize), disimpan untuk perbandingan

Sumber: `../TABLES_PART3_5080.json` → `table3_per_seed` (tabel: `../TABLES_PART3_5080.md`; protokol: `../PROTOCOL_CLOSED.md`, `../PART3_5080_PROMPT.md`).

| sistem | IN-C | IN-A | IN-R | IN-Sketch | IN-L | **rata-rata 5** | rata-rata per seed (1, 2, 3) |
|---|---|---|---|---|---|---|---|
| DOCO+P1 | 65.00 ± 0.18 | 40.03 ± 0.55 | 35.24 ± 0.41 | 27.60 ± 0.25 | 24.28 ± 2.10 | 38.43 ± 0.61 | 37.73, 38.72, 38.83 |
| PACE ViT-only (F+K2) | 65.73 ± 0.27 | 40.21 ± 0.46 | 36.71 ± 0.15 | 28.89 ± 0.40 | 26.69 ± 1.20 | 39.65 ± 0.32 | 39.40, 39.52, 40.01 |
| DINOv2-only (beku) | 62.23 ± 0.00 | 52.20 ± 0.00 | 57.02 ± 0.00 | 59.24 ± 0.00 | 18.70 ± 0.00 | 49.88 ± 0.00 | 49.88, 49.88, 49.88 |
| DOCO+DINOv2 | 70.22 ± 0.11 | 51.37 ± 0.36 | 53.51 ± 0.34 | 55.55 ± 0.58 | 26.92 ± 0.98 | 51.51 ± 0.44 | 51.01, 51.76, 51.77 |
| PACE penuh | 70.33 ± 0.18 | 51.67 ± 0.39 | 55.89 ± 0.40 | 57.31 ± 0.25 | 28.28 ± 0.70 | 52.69 ± 0.19 | 52.49, 52.73, 52.86 |

DINOv2-only beku dan tidak bergantung seed (std 0). IN-A/R/Sketch masing-masing 1 domain × 5.000 gambar; argmax atas 1.000 kelas (native, tanpa mask 200 kelas).
Catatan: DINOv2-only lebih tinggi daripada PACE penuh di IN-A, IN-R, dan IN-Sketch; keunggulan PACE pada rata-rata berasal dari IN-C dan IN-L.
