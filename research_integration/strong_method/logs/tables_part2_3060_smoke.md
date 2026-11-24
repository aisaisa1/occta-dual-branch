# Bagian 2: Tabel 1–5 dengan baris TRIADE (RTX 3060, seed 1–3)

Dihasilkan oleh research_integration/port_5080/tables_part2.py. Semua angka tabel dari satu mesin. ViT-B = preprocessing P1 (harness frozen); DINOv2 = transform evaluasi resminya; K2 dan fusi identik dengan versi 3060. Rata-rata atas domain per seed, lalu atas 3 seed. **Tebal** = terbaik, <u>garis bawah</u> = kedua. TRIADE = kelas dari PO_LR, skor unknown = energi PO_LR_ALL.

**Input belum lengkap (sel terkait dikosongkan):**

- closed closed s1 00_gaussian_noise: A0=False PO_LR=False DINO=False
- closed closed s1: PO_LR_ALL incomplete (TRIADE rows empty)
- closed closed s2 00_gaussian_noise: A0=False PO_LR=False DINO=False
- closed closed s2: PO_LR_ALL incomplete (TRIADE rows empty)
- closed closed s3 00_gaussian_noise: A0=False PO_LR=False DINO=False
- closed closed s3: PO_LR_ALL incomplete (TRIADE rows empty)

## Table 1. ImageNet → ImageNet-C (severity 5), enam dataset OOD, rata-rata 15 korupsi

| Method | Places.–C ACC | Places.–C AUC | Texture–C ACC | Texture–C AUC | iNatur.–C ACC | iNatur.–C AUC | SUN–C ACC | SUN–C AUC | SSB-H.–C ACC | SSB-H.–C AUC | NINCO–C ACC | NINCO–C AUC | Avg. ACC | Avg. AUC | Avg. H-score |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| DOCO+P1 | 65.51 | 81.46 | 65.62 | 85.59 | 65.18 | 96.57 | 65.02 | 92.45 | 65.17 | 65.79 | 65.06 | 79.43 | 65.26 | 83.55 | 72.89 |
| DINOv2-L | 62.94 | 80.02 | 62.94 | 81.55 | 62.94 | 92.16 | 62.94 | 86.00 | 62.94 | 68.31 | 62.94 | 78.98 | 62.94 | 81.17 | 70.48 |
| F | 66.72 | 80.37 | 66.12 | 85.24 | 66.43 | 97.17 | 66.32 | 92.43 | 66.60 | 66.69 | 66.45 | 79.03 | 66.44 | 83.49 | 73.61 |
| F+K2 | 66.81 | 82.53 | 66.15 | 87.09 | 66.46 | 97.69 | 66.36 | 94.03 | 66.68 | 68.62 | 66.50 | 80.78 | 66.49 | 85.12 | 74.31 |
| TRIADE | 66.72 | 86.40 | 66.12 | 88.11 | 66.43 | <u>98.56</u> | 66.32 | <u>95.92</u> | 66.60 | 66.16 | 66.45 | 81.43 | 66.44 | 86.10 | 74.57 |
| TRIADE+K2 | 66.81 | 86.52 | 66.15 | **88.28** | 66.46 | **98.58** | 66.36 | **95.97** | 66.68 | 67.43 | 66.50 | 82.08 | 66.49 | 86.48 | 74.78 |
| DOCO+DINOv2 | 70.74 | 84.22 | 70.55 | 87.07 | 70.68 | 97.37 | 70.64 | 93.18 | 70.60 | 69.26 | 70.55 | 82.54 | 70.63 | 85.61 | 77.07 |
| F+DINOv2 | 71.16 | 83.81 | 70.79 | 87.05 | 71.10 | 97.81 | 71.07 | 93.37 | 71.03 | <u>70.06</u> | 70.97 | 82.54 | 71.02 | 85.77 | 77.39 |
| F+K2+DINOv2 | **71.24** | 84.88 | **70.85** | 87.88 | **71.29** | 98.07 | **71.13** | 94.17 | **71.04** | **71.03** | **71.04** | <u>83.36</u> | **71.10** | 86.57 | 77.77 |
| TRIADE+DINOv2 | 71.16 | **86.87** | 70.79 | 88.18 | 71.10 | 98.41 | 71.07 | 95.12 | 71.03 | 69.06 | 70.97 | 83.29 | 71.02 | <u>86.82</u> | <u>77.78</u> |
| TRIADE+DINOv2+K2 | **71.24** | <u>86.86</u> | **70.85** | <u>88.20</u> | **71.29** | 98.39 | **71.13** | 95.10 | **71.04** | 69.68 | **71.04** | **83.58** | **71.10** | **86.97** | **77.90** |

Uji berpasangan (unit aliran × domain, rata-rata 3 seed):

| Perbandingan | ΔH | menang | Wilcoxon p | ΔACC | ΔAUC |
|---|---|---|---|---|---|
| F+K2+DINOv2 − DOCO+P1 | +4.88 | 88/90 | 2.4e-16 | +5.84 | +3.02 |
| F+K2+DINOv2 − DOCO+DINOv2 | +0.70 | 87/90 | 7.8e-16 | +0.47 | +0.96 |
| F+K2 − DOCO+P1 | +1.42 | 87/90 | 3.4e-16 | +1.23 | +1.57 |
| TRIADE − DOCO+P1 | +1.68 | 87/90 | 6.8e-16 | +1.18 | +2.55 |
| TRIADE+DINOv2+K2 − DOCO+DINOv2 | +0.83 | 86/90 | 5.8e-15 | +0.47 | +1.36 |
| TRIADE+DINOv2+K2 − F+K2+DINOv2 | +0.13 | 65/90 | 6.5e-04 | +0.00 | +0.40 |
| TRIADE+K2 − F+K2 | +0.47 | 75/90 | 2.5e-08 | +0.00 | +1.35 |

## Table 2. ImageNet-L → LAION-C (intensity 3), enam dataset OOD-L, rata-rata 6 korupsi

| Method | Places.–C ACC | Places.–C AUC | Texture–C ACC | Texture–C AUC | iNatur.–C ACC | iNatur.–C AUC | SUN–C ACC | SUN–C AUC | SSB-H.–C ACC | SSB-H.–C AUC | NINCO–C ACC | NINCO–C AUC | Avg. ACC | Avg. AUC | Avg. H-score |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| DOCO+P1 | 23.11 | 62.30 | 21.00 | 57.05 | 17.04 | 65.41 | 23.09 | 65.18 | 26.18 | 53.15 | 21.23 | 57.27 | 21.94 | 60.06 | 30.47 |
| DINOv2-L | 18.72 | 53.67 | 18.72 | 50.01 | 18.72 | 66.85 | 18.72 | 58.87 | 18.72 | **58.42** | 18.72 | 60.67 | 18.72 | 58.08 | 24.21 |
| F | 25.52 | 62.10 | 23.49 | 64.17 | 20.90 | 68.69 | 25.23 | 67.88 | 26.98 | 52.15 | 23.82 | 57.75 | 24.32 | 62.12 | 32.68 |
| F+K2 | 25.67 | 63.24 | 23.62 | 64.55 | 21.00 | 69.76 | 25.41 | 69.38 | 27.08 | 52.97 | 23.95 | 58.72 | 24.46 | 63.10 | 33.05 |
| TRIADE | 25.52 | **65.37** | 23.49 | <u>69.38</u> | 20.90 | 77.79 | 25.23 | 71.53 | 26.98 | 52.52 | 23.82 | 56.25 | 24.32 | 65.47 | 33.12 |
| TRIADE+K2 | 25.67 | <u>64.82</u> | 23.62 | **69.47** | 21.00 | **81.25** | 25.41 | **73.01** | 27.08 | 52.69 | 23.95 | 57.01 | 24.46 | 66.37 | 33.31 |
| DOCO+DINOv2 | 26.60 | 61.69 | 25.22 | 55.29 | 23.25 | 69.13 | 26.77 | 66.36 | 28.09 | 56.65 | 25.37 | 60.89 | 25.88 | 61.67 | 33.12 |
| F+DINOv2 | 27.85 | 61.45 | 26.67 | 60.44 | 25.35 | 71.30 | 27.96 | 68.42 | 28.67 | 55.68 | 26.72 | 61.11 | 27.20 | 63.07 | 34.60 |
| F+K2+DINOv2 | **28.05** | 61.94 | **26.85** | 60.09 | **25.58** | 71.38 | **28.09** | 68.81 | **28.68** | 56.30 | **26.84** | <u>61.59</u> | **27.35** | 63.35 | 34.86 |
| TRIADE+DINOv2 | 27.85 | 63.31 | 26.67 | 65.03 | 25.35 | 79.97 | 27.96 | 72.37 | 28.67 | <u>56.84</u> | 26.72 | **61.62** | 27.20 | <u>66.52</u> | <u>35.05</u> |
| TRIADE+DINOv2+K2 | **28.05** | 63.63 | **26.85** | 64.65 | **25.58** | <u>80.30</u> | **28.09** | <u>72.59</u> | **28.68** | 56.80 | **26.84** | 61.42 | **27.35** | **66.57** | **35.24** |

Uji berpasangan (unit aliran × domain, rata-rata 3 seed):

| Perbandingan | ΔH | menang | Wilcoxon p | ΔACC | ΔAUC |
|---|---|---|---|---|---|
| F+K2+DINOv2 − DOCO+P1 | +4.39 | 19/36 | 4.3e-02 | +5.41 | +3.29 |
| F+K2+DINOv2 − DOCO+DINOv2 | +1.74 | 25/36 | 1.7e-03 | +1.46 | +1.68 |
| F+K2 − DOCO+P1 | +2.58 | 23/36 | 4.1e-03 | +2.51 | +3.04 |
| TRIADE − DOCO+P1 | +2.65 | 23/36 | 9.5e-03 | +2.38 | +5.41 |
| TRIADE+DINOv2+K2 − DOCO+DINOv2 | +2.12 | 23/36 | 1.2e-03 | +1.46 | +4.90 |
| TRIADE+DINOv2+K2 − F+K2+DINOv2 | +0.38 | 28/36 | 1.3e-03 | +0.00 | +3.21 |
| TRIADE+K2 − F+K2 | +0.25 | 22/36 | 4.4e-02 | +0.00 | +3.27 |

## Table 3. Accuracy (%) under the closed-set setting

IN-A, IN-R, IN-Sketch, IN-L belum diport (bagian 3); Avg. hanya bila kelima kolom lengkap. Di closed-set TRIADE = F (kelas dari PO_LR; cabang deteksi tidak dipakai).

| Method | IN-C | IN-A | IN-R | IN-Sketch | IN-L | Avg. |
|---|---|---|---|---|---|---|
| DOCO+P1 | – | – | – | – | – | – |
| DINOv2-L | – | – | – | – | – | – |
| F | – | – | – | – | – | – |
| F+K2 | – | – | – | – | – | – |
| TRIADE | – | – | – | – | – | – |
| TRIADE+K2 | – | – | – | – | – | – |
| DOCO+DINOv2 | – | – | – | – | – | – |
| F+DINOv2 | – | – | – | – | – | – |
| F+K2+DINOv2 | – | – | – | – | – | – |
| TRIADE+DINOv2 | – | – | – | – | – | – |
| TRIADE+DINOv2+K2 | – | – | – | – | – | – |

## Table 4. Ablation study (rata-rata enam aliran; closed-set IN-C ACC)

| # | Konfigurasi | PO_LR | PO_LR_ALL (skor) | K2 | DINO (kelas) | DINO (skor) | IN-C ACC | IN-C AUC | IN-C H | LAION-C ACC | LAION-C AUC | LAION-C H | Closed ACC |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | DOCO+P1 |  |  |  |  |  | 65.26 | 83.55 | 72.89 | 21.94 | 60.06 | 30.47 | – |
| 2 | F | ✓ |  |  |  |  | 66.44 | 83.49 | 73.61 | 24.32 | 62.12 | 32.68 | – |
| 3 | F+K2 | ✓ |  | ✓ |  |  | 66.49 | 85.12 | 74.31 | 24.46 | 63.10 | 33.05 | – |
| 4 | TRIADE | ✓ | ✓ |  |  |  | 66.44 | 86.10 | 74.57 | 24.32 | 65.47 | 33.12 | – |
| 5 | TRIADE+K2 | ✓ | ✓ | ✓ |  |  | 66.49 | 86.48 | 74.78 | 24.46 | 66.37 | 33.31 | – |
| 6 | F+K2+DINOv2 cls-only | ✓ |  | ✓ | ✓ |  | 71.10 | 85.12 | 77.11 | 27.35 | 63.10 | 34.34 | – |
| 7 | F+K2+DINOv2 det-only | ✓ |  | ✓ |  | ✓ | 66.49 | 86.57 | 74.91 | 24.46 | 63.35 | 33.09 | – |
| 8 | DOCO+K2+DINOv2 |  |  | ✓ | ✓ | ✓ | 70.69 | 86.28 | 77.39 | 26.07 | 61.84 | 33.40 | – |
| 9 | F+DINOv2 | ✓ |  |  | ✓ | ✓ | 71.02 | 85.77 | 77.39 | 27.20 | 63.07 | 34.60 | – |
| 10 | F+K2+DINOv2 | ✓ |  | ✓ | ✓ | ✓ | 71.10 | 86.57 | 77.77 | 27.35 | 63.35 | 34.86 | – |
| 11 | TRIADE+DINOv2 | ✓ | ✓ |  | ✓ | ✓ | 71.02 | 86.82 | 77.78 | 27.20 | 66.52 | 35.05 | – |
| 12 | TRIADE+DINOv2+K2 | ✓ | ✓ | ✓ | ✓ | ✓ | 71.10 | 86.97 | 77.90 | 27.35 | 66.57 | 35.24 | – |

Catatan: closed-set tidak punya unknown, jadi komponen skor (PO_LR_ALL, DINO skor) tidak memengaruhi kolom Closed ACC.

## Table 5. Efisiensi terukur (RTX 3060)

Waktu = wall time harness per domain (9.984 citra, termasuk loading dan gate per batch yang sama untuk semua arm ViT); DINOv2 = inferensi beku batch 128 (TIMING.json); K2 dan fusi = CPU numpy di skrip ini. VRAM = puncak reserved PyTorch.

| Komponen | domain terukur | s / domain | ms / citra | VRAM puncak (GiB) |
|---|---|---|---|---|
| A0 | 252 | 280.1 | 28.059 | 7.12 |
| PO_LR | 378 | 286.8 | 28.729 | 8.36 |
| PO_LR_ALL | 378 | 309.5 | 31.000 | 7.46 |
| K2 (CPU) | – | 0.2 | 0.016 | 0.00 |
| fusi (CPU) | – | 1.1 | 0.108 | 0.00 |

| Sistem | komponen | s / domain | relatif DOCO | VRAM puncak berurutan (GiB) | VRAM bila paralel (GiB) |
|---|---|---|---|---|---|
| DOCO+P1 | A0 | 280.1 | 1.00× | 7.12 | 7.12 |
| F | PO_LR | 286.8 | 1.02× | 8.36 | 8.36 |
| F+K2 | PO_LR + K2 (CPU) | 287.0 | 1.02× | 8.36 | 8.36 |
| TRIADE | PO_LR + PO_LR_ALL | 596.3 | 2.13× | 8.36 | 15.82 |
| DOCO+DINOv2 | A0 + DINOv2-L + fusi (CPU) | – | – | – | – |
| F+K2+DINOv2 | PO_LR + K2 (CPU) + DINOv2-L + fusi (CPU) | – | – | – | – |
| TRIADE+DINOv2+K2 | PO_LR + PO_LR_ALL + K2 (CPU) + DINOv2-L + fusi (CPU) | – | – | – | – |
