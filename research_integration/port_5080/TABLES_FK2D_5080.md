# F + K2 + DINOv2 — Tabel 1, Tabel 3, dan ablation (RTX 5080, seed 1–3)

Dihasilkan oleh research_integration/port_5080/tables_fk2d.py. Semua angka dari 5080; tidak dicampur dengan 3060. Preprocessing ViT-B = P1 (harness 5080); DINOv2 = transform evaluasi resminya; K2 dan fusi identik dengan versi 3060. Rata-rata atas domain per seed, lalu rata-rata 3 seed. **Tebal** = terbaik, <u>garis bawah</u> = kedua.

## Table 1. ImageNet → ImageNet-C (severity 5, κ = 0,5), enam dataset OOD, rata-rata 15 korupsi

| Method | Places.–C ACC | Places.–C AUC | Texture–C ACC | Texture–C AUC | iNatur.–C ACC | iNatur.–C AUC | SUN–C ACC | SUN–C AUC | SSB-H.–C ACC | SSB-H.–C AUC | NINCO–C ACC | NINCO–C AUC | Avg. ACC | Avg. AUC | Avg. H-score |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| DOCO+P1 | 65.41 | 81.39 | 64.89 | 85.37 | 64.92 | 96.76 | 65.06 | 92.34 | 65.00 | 65.99 | 64.83 | 79.35 | 65.02 | 83.53 | 72.73 |
| DINOv2-L | 62.21 | 79.83 | 62.21 | 81.40 | 62.21 | 92.06 | 62.21 | 85.83 | 62.21 | 68.02 | 62.21 | 78.78 | 62.21 | 80.99 | 69.91 |
| F | 66.18 | 79.87 | 65.92 | 84.94 | 66.35 | 97.06 | 66.04 | 92.45 | 66.34 | 67.13 | 66.65 | 78.90 | 66.25 | 83.39 | 73.46 |
| F+K2 | 66.28 | 82.26 | 65.95 | <u>87.02</u> | 66.37 | 97.63 | 66.12 | <u>93.80</u> | 66.44 | 69.12 | 66.73 | 80.85 | 66.32 | 85.11 | 74.20 |
| DOCO+DINOv2 | 70.51 | <u>84.07</u> | 69.99 | 86.94 | 70.34 | 97.42 | 70.41 | 93.03 | 70.18 | 69.38 | 70.24 | 82.46 | 70.28 | 85.55 | 76.84 |
| F+DINOv2 | <u>70.69</u> | 83.56 | <u>70.35</u> | 86.88 | <u>70.79</u> | <u>97.74</u> | <u>70.64</u> | 93.30 | <u>70.67</u> | <u>70.16</u> | <u>71.06</u> | <u>82.55</u> | <u>70.70</u> | <u>85.70</u> | <u>77.16</u> |
| F+K2+DINOv2 | **70.76** | **84.75** | **70.44** | **87.84** | **71.03** | **98.03** | **70.76** | **93.96** | **70.68** | **71.18** | **71.08** | **83.47** | **70.79** | **86.54** | **77.57** |

Uji berpasangan (unit aliran × domain, rata-rata seed; hanya bila 3 seed lengkap):

| Perbandingan | ΔH | menang | Wilcoxon p | ΔACC | ΔAUC |
|---|---|---|---|---|---|
| F+K2+DINOv2 − DOCO+P1 | +4.84 | 88/90 | 2.1e-16 | +5.77 | +3.01 |
| F+K2+DINOv2 − DOCO+DINOv2 | +0.73 | 87/90 | 3.3e-16 | +0.51 | +0.99 |
| F+K2 − DOCO+P1 | +1.47 | 86/90 | 5.1e-16 | +1.30 | +1.58 |

## Table 3. Accuracy (%) under the closed-set setting

Kolom IN-A, IN-R, IN-Sketch, IN-L belum tersedia di 5080 (port closed-set dataset tersebut belum ada); Avg. hanya dihitung bila kelima kolom lengkap.

| Method | IN-C | IN-A | IN-R | IN-Sketch | IN-L | Avg. |
|---|---|---|---|---|---|---|
| DOCO+P1 | 65.00 | – | – | – | – | – |
| DINOv2-L | 62.23 | – | – | – | – | – |
| F | 65.58 | – | – | – | – | – |
| F+K2 | 65.73 | – | – | – | – | – |
| DOCO+DINOv2 | 70.22 | – | – | – | – | – |
| F+DINOv2 | <u>70.28</u> | – | – | – | – | – |
| F+K2+DINOv2 | **70.33** | – | – | – | – | – |

## Table 4. Ablation study (rata-rata Tabel 1 enam aliran; closed-set IN-C ACC)

| # | Konfigurasi | PO_LR | K2 | DINO (kelas) | DINO (skor) | IN-C ACC | IN-C AUC | IN-C H | Closed ACC |
|---|---|---|---|---|---|---|---|---|---|
| 1 | DOCO+P1 |  |  |  |  | 65.02 | 83.53 | 72.73 | 65.00 |
| 2 | F | ✓ |  |  |  | 66.25 | 83.39 | 73.46 | 65.58 |
| 3 | F+K2 | ✓ | ✓ |  |  | 66.32 | 85.11 | 74.20 | 65.73 |
| 4 | F+K2+DINOv2 cls-only | ✓ | ✓ | ✓ |  | 70.79 | 85.11 | 76.92 | 70.33 |
| 5 | F+K2+DINOv2 det-only | ✓ | ✓ |  | ✓ | 66.32 | 86.54 | 74.79 | 65.73 |
| 6 | DOCO+K2+DINOv2 |  | ✓ | ✓ | ✓ | 70.36 | 86.23 | 77.18 | 70.26 |
| 7 | F+DINOv2 | ✓ |  | ✓ | ✓ | 70.70 | 85.70 | 77.16 | 70.28 |
| 8 | F+K2+DINOv2 | ✓ | ✓ | ✓ | ✓ | 70.79 | 86.54 | 77.57 | 70.33 |

Catatan: closed-set tidak punya unknown, jadi ablation skor (det-only) tidak berlaku untuk kolom closed-set ACC.
