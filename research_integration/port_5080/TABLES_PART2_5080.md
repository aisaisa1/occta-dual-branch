# Bagian 2: Tabel 1–5 dengan baris TRIADE (RTX 5080, seed 1–3)

Dihasilkan oleh research_integration/port_5080/tables_part2.py. Semua angka tabel dari satu mesin. ViT-B = preprocessing P1 (harness frozen); DINOv2 = transform evaluasi resminya; K2 dan fusi identik dengan versi 3060. Rata-rata atas domain per seed, lalu atas 3 seed. **Tebal** = terbaik, <u>garis bawah</u> = kedua. TRIADE = kelas dari PO_LR, skor unknown = energi PO_LR_ALL.

## Table 1. ImageNet → ImageNet-C (severity 5), enam dataset OOD, rata-rata 15 korupsi

| Method | Places.–C ACC | Places.–C AUC | Texture–C ACC | Texture–C AUC | iNatur.–C ACC | iNatur.–C AUC | SUN–C ACC | SUN–C AUC | SSB-H.–C ACC | SSB-H.–C AUC | NINCO–C ACC | NINCO–C AUC | Avg. ACC | Avg. AUC | Avg. H-score |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| DOCO+P1 | 65.41 | 81.39 | 64.89 | 85.37 | 64.92 | 96.76 | 65.06 | 92.34 | 65.00 | 65.99 | 64.83 | 79.35 | 65.02 | 83.53 | 72.73 |
| DINOv2-L | 62.21 | 79.83 | 62.21 | 81.40 | 62.21 | 92.06 | 62.21 | 85.83 | 62.21 | 68.02 | 62.21 | 78.78 | 62.21 | 80.99 | 69.91 |
| F | 66.18 | 79.87 | 65.92 | 84.94 | 66.35 | 97.06 | 66.04 | 92.45 | 66.34 | 67.13 | 66.65 | 78.90 | 66.25 | 83.39 | 73.46 |
| F+K2 | 66.28 | 82.26 | 65.95 | 87.02 | 66.37 | 97.63 | 66.12 | 93.80 | 66.44 | 69.12 | 66.73 | 80.85 | 66.32 | 85.11 | 74.20 |
| TRIADE | 66.18 | 86.35 | 65.92 | 87.95 | 66.35 | <u>98.37</u> | 66.04 | <u>95.60</u> | 66.34 | 66.80 | 66.65 | 80.63 | 66.25 | 85.95 | 74.42 |
| TRIADE+K2 | 66.28 | 86.47 | 65.95 | **88.10** | 66.37 | **98.40** | 66.12 | **95.67** | 66.44 | 68.05 | 66.73 | 81.28 | 66.32 | 86.33 | 74.63 |
| DOCO+DINOv2 | 70.51 | 84.07 | 69.99 | 86.94 | 70.34 | 97.42 | 70.41 | 93.03 | 70.18 | 69.38 | 70.24 | 82.46 | 70.28 | 85.55 | 76.84 |
| F+DINOv2 | 70.69 | 83.56 | 70.35 | 86.88 | 70.79 | 97.74 | 70.64 | 93.30 | 70.67 | <u>70.16</u> | 71.06 | 82.55 | 70.70 | 85.70 | 77.16 |
| F+K2+DINOv2 | **70.76** | 84.75 | **70.44** | 87.84 | **71.03** | 98.03 | **70.76** | 93.96 | **70.68** | **71.18** | **71.08** | **83.47** | **70.79** | 86.54 | <u>77.57</u> |
| TRIADE+DINOv2 | 70.69 | **86.70** | 70.35 | 87.96 | 70.79 | 98.28 | 70.64 | 94.81 | 70.67 | 69.30 | 71.06 | 82.74 | 70.70 | <u>86.63</u> | 77.51 |
| TRIADE+DINOv2+K2 | **70.76** | <u>86.70</u> | **70.44** | <u>87.97</u> | **71.03** | 98.27 | **70.76** | 94.80 | **70.68** | 69.91 | **71.08** | <u>83.02</u> | **70.79** | **86.78** | **77.64** |

Uji berpasangan (unit aliran × domain, rata-rata 3 seed):

| Perbandingan | ΔH | menang | Wilcoxon p | ΔACC | ΔAUC |
|---|---|---|---|---|---|
| F+K2+DINOv2 − DOCO+P1 | +4.84 | 88/90 | 2.1e-16 | +5.77 | +3.01 |
| F+K2+DINOv2 − DOCO+DINOv2 | +0.73 | 87/90 | 3.3e-16 | +0.51 | +0.99 |
| F+K2 − DOCO+P1 | +1.47 | 86/90 | 5.1e-16 | +1.30 | +1.58 |
| TRIADE − DOCO+P1 | +1.69 | 89/90 | 1.9e-16 | +1.23 | +2.42 |
| TRIADE+DINOv2+K2 − DOCO+DINOv2 | +0.81 | 85/90 | 1.2e-15 | +0.51 | +1.23 |
| TRIADE+DINOv2+K2 − F+K2+DINOv2 | +0.07 | 56/90 | 5.1e-02 | +0.00 | +0.24 |
| TRIADE+K2 − F+K2 | +0.43 | 71/90 | 3.9e-07 | +0.00 | +1.21 |

## Table 2. ImageNet-L → LAION-C (intensity 3), enam dataset OOD-L, rata-rata 6 korupsi

| Method | Places.–C ACC | Places.–C AUC | Texture–C ACC | Texture–C AUC | iNatur.–C ACC | iNatur.–C AUC | SUN–C ACC | SUN–C AUC | SSB-H.–C ACC | SSB-H.–C AUC | NINCO–C ACC | NINCO–C AUC | Avg. ACC | Avg. AUC | Avg. H-score |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| DOCO+P1 | 23.13 | 62.08 | 21.37 | 58.46 | 17.21 | 64.97 | 23.26 | 66.14 | 25.84 | 52.88 | 21.69 | 57.66 | 22.08 | 60.37 | 30.66 |
| DINOv2-L | 18.72 | 53.67 | 18.72 | 50.01 | 18.72 | 66.85 | 18.72 | 58.87 | 18.72 | **58.42** | 18.72 | 60.67 | 18.72 | 58.08 | 24.21 |
| F | 25.60 | 64.03 | 24.32 | 64.82 | 20.87 | 69.34 | 25.64 | 70.37 | 26.75 | 52.25 | 23.87 | 58.71 | 24.51 | 63.25 | 33.04 |
| F+K2 | 25.73 | **64.81** | 24.44 | 64.95 | 21.00 | 70.35 | 25.75 | 71.01 | 26.86 | 53.10 | 23.99 | 59.73 | 24.63 | 63.99 | 33.36 |
| TRIADE | 25.60 | <u>64.73</u> | 24.32 | <u>65.98</u> | 20.87 | 78.71 | 25.64 | 72.09 | 26.75 | 50.66 | 23.87 | 58.37 | 24.51 | 65.09 | 33.27 |
| TRIADE+K2 | 25.73 | 64.46 | 24.44 | **66.02** | 21.00 | **80.96** | 25.75 | **73.91** | 26.86 | 50.66 | 23.99 | 59.07 | 24.63 | 65.85 | 33.44 |
| DOCO+DINOv2 | 26.56 | 61.45 | 25.65 | 56.36 | 23.72 | 69.11 | 26.73 | 67.21 | 27.99 | <u>56.46</u> | 25.66 | 61.16 | 26.05 | 61.96 | 33.32 |
| F+DINOv2 | 27.98 | 62.85 | 27.22 | 61.27 | 25.24 | 71.81 | 28.00 | 70.33 | 28.48 | 55.86 | 26.71 | 61.68 | 27.27 | 63.97 | 34.82 |
| F+K2+DINOv2 | **28.03** | 63.10 | **27.44** | 60.73 | **25.40** | 72.02 | **28.26** | 70.28 | **28.51** | 56.43 | **26.77** | 62.30 | **27.40** | 64.14 | 35.03 |
| TRIADE+DINOv2 | 27.98 | 63.08 | 27.22 | 62.10 | 25.24 | 80.76 | 28.00 | 72.30 | 28.48 | 55.78 | 26.71 | **63.13** | 27.27 | **66.19** | <u>35.07</u> |
| TRIADE+DINOv2+K2 | **28.03** | 63.30 | **27.44** | 61.63 | **25.40** | <u>80.96</u> | **28.26** | <u>72.75</u> | **28.51** | 55.59 | **26.77** | <u>62.90</u> | **27.40** | <u>66.19</u> | **35.22** |

Uji berpasangan (unit aliran × domain, rata-rata 3 seed):

| Perbandingan | ΔH | menang | Wilcoxon p | ΔACC | ΔAUC |
|---|---|---|---|---|---|
| F+K2+DINOv2 − DOCO+P1 | +4.37 | 18/36 | 5.3e-02 | +5.32 | +3.78 |
| F+K2+DINOv2 − DOCO+DINOv2 | +1.72 | 29/36 | 6.5e-04 | +1.35 | +2.18 |
| F+K2 − DOCO+P1 | +2.70 | 24/36 | 3.7e-03 | +2.55 | +3.63 |
| TRIADE − DOCO+P1 | +2.60 | 22/36 | 1.2e-02 | +2.43 | +4.72 |
| TRIADE+DINOv2+K2 − DOCO+DINOv2 | +1.90 | 26/36 | 1.1e-03 | +1.35 | +4.23 |
| TRIADE+DINOv2+K2 − F+K2+DINOv2 | +0.18 | 19/36 | 1.8e-01 | +0.00 | +2.04 |
| TRIADE+K2 − F+K2 | +0.08 | 20/36 | 4.3e-01 | +0.00 | +1.86 |

Parity Tabel 1 vs TABLES_FK2D_5080.json (bagian 1): 21 sel, max |selisih| = 0.0000

Pembanding lintas mesin (bukan bagian tabel): Avg. H LAION-C 3060 → 5080: DOCO+P1 30.47 → 30.66; DINOv2-L 24.21 → 24.21; F 32.68 → 33.04; F+K2 33.05 → 33.36; TRIADE 33.12 → 33.27; TRIADE+K2 33.31 → 33.44; DOCO+DINOv2 33.12 → 33.32; F+DINOv2 34.60 → 34.82; F+K2+DINOv2 34.86 → 35.03; TRIADE+DINOv2 35.05 → 35.07; TRIADE+DINOv2+K2 35.24 → 35.22

Gate sanity LAION (amandemen L4; L5: FAIL hanya dilaporkan, keputusan pengguna 2026-11-24):

- places365: ACC 25.09 [20.86, 25.13], AUC-energi 66.17 [59.63, 66.13] -> FAIL
- textures: ACC 22.76 [18.83, 22.73], AUC-energi 63.59 [55.82, 58.48] -> FAIL
- inaturalist: ACC 17.22 [15.53, 19.01], AUC-energi 63.23 [64.01, 66.71] -> FAIL
- sun: ACC 23.34 [22.01, 24.24], AUC-energi 67.26 [61.80, 67.92] -> PASS
- ssb_hard: ACC 25.35 [24.62, 27.75], AUC-energi 53.56 [51.17, 54.67] -> PASS
- ninco: ACC 21.28 [19.44, 22.88], AUC-energi 55.99 [55.28, 58.98] -> PASS

## Table 3. Accuracy (%) under the closed-set setting

IN-A, IN-R, IN-Sketch, IN-L belum diport (bagian 3); Avg. hanya bila kelima kolom lengkap. Di closed-set TRIADE = F (kelas dari PO_LR; cabang deteksi tidak dipakai).

| Method | IN-C | IN-A | IN-R | IN-Sketch | IN-L | Avg. |
|---|---|---|---|---|---|---|
| DOCO+P1 | 65.00 | – | – | – | – | – |
| DINOv2-L | 62.23 | – | – | – | – | – |
| F | 65.58 | – | – | – | – | – |
| F+K2 | 65.73 | – | – | – | – | – |
| TRIADE | 65.58 | – | – | – | – | – |
| TRIADE+K2 | 65.73 | – | – | – | – | – |
| DOCO+DINOv2 | 70.22 | – | – | – | – | – |
| F+DINOv2 | 70.28 | – | – | – | – | – |
| F+K2+DINOv2 | **70.33** | – | – | – | – | – |
| TRIADE+DINOv2 | 70.28 | – | – | – | – | – |
| TRIADE+DINOv2+K2 | **70.33** | – | – | – | – | – |

## Table 4. Ablation study (rata-rata enam aliran; closed-set IN-C ACC)

| # | Konfigurasi | PO_LR | PO_LR_ALL (skor) | K2 | DINO (kelas) | DINO (skor) | IN-C ACC | IN-C AUC | IN-C H | LAION-C ACC | LAION-C AUC | LAION-C H | Closed ACC |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | DOCO+P1 |  |  |  |  |  | 65.02 | 83.53 | 72.73 | 22.08 | 60.37 | 30.66 | 65.00 |
| 2 | F | ✓ |  |  |  |  | 66.25 | 83.39 | 73.46 | 24.51 | 63.25 | 33.04 | 65.58 |
| 3 | F+K2 | ✓ |  | ✓ |  |  | 66.32 | 85.11 | 74.20 | 24.63 | 63.99 | 33.36 | 65.73 |
| 4 | TRIADE | ✓ | ✓ |  |  |  | 66.25 | 85.95 | 74.42 | 24.51 | 65.09 | 33.27 | 65.58 |
| 5 | TRIADE+K2 | ✓ | ✓ | ✓ |  |  | 66.32 | 86.33 | 74.63 | 24.63 | 65.85 | 33.44 | 65.73 |
| 6 | F+K2+DINOv2 cls-only | ✓ |  | ✓ | ✓ |  | 70.79 | 85.11 | 76.92 | 27.40 | 63.99 | 34.53 | 70.33 |
| 7 | F+K2+DINOv2 det-only | ✓ |  | ✓ |  | ✓ | 66.32 | 86.54 | 74.79 | 24.63 | 64.14 | 33.40 | 65.73 |
| 8 | DOCO+K2+DINOv2 |  |  | ✓ | ✓ | ✓ | 70.36 | 86.23 | 77.18 | 26.26 | 62.15 | 33.64 | 70.26 |
| 9 | F+DINOv2 | ✓ |  |  | ✓ | ✓ | 70.70 | 85.70 | 77.16 | 27.27 | 63.97 | 34.82 | 70.28 |
| 10 | F+K2+DINOv2 | ✓ |  | ✓ | ✓ | ✓ | 70.79 | 86.54 | 77.57 | 27.40 | 64.14 | 35.03 | 70.33 |
| 11 | TRIADE+DINOv2 | ✓ | ✓ |  | ✓ | ✓ | 70.70 | 86.63 | 77.51 | 27.27 | 66.19 | 35.07 | 70.28 |
| 12 | TRIADE+DINOv2+K2 | ✓ | ✓ | ✓ | ✓ | ✓ | 70.79 | 86.78 | 77.64 | 27.40 | 66.19 | 35.22 | 70.33 |

Catatan: closed-set tidak punya unknown, jadi komponen skor (PO_LR_ALL, DINO skor) tidak memengaruhi kolom Closed ACC.

## Table 5. Efisiensi terukur (RTX 5080)

Waktu = wall time harness per domain (9.984 citra, termasuk loading dan gate per batch yang sama untuk semua arm ViT); DINOv2 = inferensi beku batch 128 (TIMING.json); K2 dan fusi = CPU numpy di skrip ini. VRAM = puncak reserved PyTorch.

| Komponen | domain terukur | s / domain | ms / citra | VRAM puncak (GiB) |
|---|---|---|---|---|
| A0 | 254 | 103.9 | 10.406 | 7.35 |
| PO_LR | 378 | 105.4 | 10.554 | 9.17 |
| PO_LR_ALL | 378 | 136.7 | 13.691 | 6.22 |
| DINOv2-L | 72 | 61.1 | 6.119 | 5.34 |
| K2 (CPU) | – | 0.2 | 0.016 | 0.00 |
| fusi (CPU) | – | 0.6 | 0.062 | 0.00 |

| Sistem | komponen | s / domain | relatif DOCO | VRAM puncak berurutan (GiB) | VRAM bila paralel (GiB) |
|---|---|---|---|---|---|
| DOCO+P1 | A0 | 103.9 | 1.00× | 7.35 | 7.35 |
| F | PO_LR | 105.4 | 1.01× | 9.17 | 9.17 |
| F+K2 | PO_LR + K2 (CPU) | 105.5 | 1.02× | 9.17 | 9.17 |
| TRIADE | PO_LR + PO_LR_ALL | 242.1 | 2.33× | 9.17 | 15.39 |
| DOCO+DINOv2 | A0 + DINOv2-L + fusi (CPU) | 165.6 | 1.59× | 7.35 | 12.69 |
| F+K2+DINOv2 | PO_LR + K2 (CPU) + DINOv2-L + fusi (CPU) | 167.2 | 1.61× | 9.17 | 14.50 |
| TRIADE+DINOv2+K2 | PO_LR + PO_LR_ALL + K2 (CPU) + DINOv2-L + fusi (CPU) | 303.9 | 2.93× | 9.17 | 20.73 |
