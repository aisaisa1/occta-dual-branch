# F + K2 + DINOv2 — Tabel 1, Tabel 3, dan ablation (RTX 5080, seed 1–3)

Dihasilkan oleh research_integration/port_5080/tables_fk2d.py. Semua angka dari 5080; tidak dicampur dengan 3060. Preprocessing ViT-B = P1 (harness 5080); DINOv2 = transform evaluasi resminya; K2 dan fusi identik dengan versi 3060. Rata-rata atas domain per seed, lalu rata-rata 3 seed. **Tebal** = terbaik, <u>garis bawah</u> = kedua.

**Input belum lengkap (sel terkait dikosongkan):**

- closed s1 00_gaussian_noise: A0=False PO_LR=False DINO=False
- closed s2 00_gaussian_noise: A0=False PO_LR=False DINO=False
- closed s3 00_gaussian_noise: A0=False PO_LR=False DINO=False

## Table 1. ImageNet → ImageNet-C (severity 5, κ = 0,5), enam dataset OOD, rata-rata 15 korupsi

| Metode | places365 ACC | AUC | H | textures ACC | AUC | H | inaturalist ACC | AUC | H | sun ACC | AUC | H | ssb_hard ACC | AUC | H | ninco ACC | AUC | H | Avg ACC | Avg AUC | Avg H |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| DOCO+P1 | 65.51 | 81.46 | 72.48 | 65.62 | 85.59 | 74.18 | 65.18 | 96.57 | 77.63 | 65.02 | 92.45 | 76.16 | 65.17 | 65.79 | 65.44 | 65.06 | 79.43 | 71.45 | 65.26 | 83.55 | 72.89 |
| DINOv2-L | 62.94 | 80.02 | 70.08 | 62.94 | 81.55 | 70.83 | 62.94 | 92.16 | 74.52 | 62.94 | 86.00 | 72.31 | 62.94 | 68.31 | 65.32 | 62.94 | 78.98 | 69.83 | 62.94 | 81.17 | 70.48 |
| F | 66.72 | 80.37 | 72.78 | 66.12 | 85.24 | 74.36 | 66.43 | 97.17 | 78.73 | 66.32 | 92.43 | 77.05 | 66.60 | 66.69 | 66.61 | 66.45 | 79.03 | 72.13 | 66.44 | 83.49 | 73.61 |
| F+K2 | 66.81 | 82.53 | 73.73 | 66.15 | <u>87.09</u> | 75.07 | 66.46 | 97.69 | 78.92 | 66.36 | <u>94.03</u> | 77.64 | 66.68 | 68.62 | 67.60 | 66.50 | 80.78 | 72.88 | 66.49 | 85.12 | 74.31 |
| DOCO+DINOv2 | 70.74 | <u>84.22</u> | 76.76 | 70.55 | 87.07 | 77.85 | 70.68 | 97.37 | 81.73 | 70.64 | 93.18 | 80.19 | 70.60 | 69.26 | 69.90 | 70.55 | 82.54 | 76.01 | 70.63 | 85.61 | 77.07 |
| F+DINOv2 | <u>71.16</u> | 83.81 | <u>76.85</u> | <u>70.79</u> | 87.05 | <u>77.98</u> | <u>71.10</u> | <u>97.81</u> | <u>82.17</u> | <u>71.07</u> | 93.37 | <u>80.54</u> | <u>71.03</u> | <u>70.06</u> | <u>70.52</u> | <u>70.97</u> | <u>82.54</u> | <u>76.26</u> | <u>71.02</u> | <u>85.77</u> | <u>77.39</u> |
| F+K2+DINOv2 | **71.24** | **84.88** | **77.34** | **70.85** | **87.88** | **78.36** | **71.29** | **98.07** | **82.39** | **71.13** | **94.17** | **80.88** | **71.04** | **71.03** | **71.01** | **71.04** | **83.36** | **76.65** | **71.10** | **86.57** | **77.77** |

Uji berpasangan (unit aliran × domain, rata-rata seed; hanya bila 3 seed lengkap):

| Perbandingan | ΔH | menang | Wilcoxon p | ΔACC | ΔAUC |
|---|---|---|---|---|---|
| F+K2+DINOv2 − DOCO+P1 | +4.88 | 88/90 | 2.4e-16 | +5.84 | +3.02 |
| F+K2+DINOv2 − DOCO+DINOv2 | +0.70 | 87/90 | 7.8e-16 | +0.47 | +0.96 |
| F+K2 − DOCO+P1 | +1.42 | 87/90 | 3.4e-16 | +1.23 | +1.57 |

## Table 3. Akurasi (%) closed-set ImageNet-C (severity 5), per korupsi

| Metode | gaussi | shot | impuls | defocu | glass | motion | zoom | snow | frost | fog | bright | contra | elasti | pixela | jpeg | Avg |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| DOCO+P1 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| DINOv2-L | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| F | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| F+K2 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| DOCO+DINOv2 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| F+DINOv2 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| F+K2+DINOv2 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |

## Ablation (rata-rata Tabel 1 enam aliran; closed-set ACC)

| # | Konfigurasi | PO_LR | K2 | DINO (kelas) | DINO (skor) | IN-C ACC | IN-C AUC | IN-C H | Closed ACC |
|---|---|---|---|---|---|---|---|---|---|
| 1 | DOCO+P1 |  |  |  |  | 65.26 | 83.55 | 72.89 | – |
| 2 | F | ✓ |  |  |  | 66.44 | 83.49 | 73.61 | – |
| 3 | F+K2 | ✓ | ✓ |  |  | 66.49 | 85.12 | 74.31 | – |
| 4 | F+K2+DINOv2 cls-only | ✓ | ✓ | ✓ |  | 71.10 | 85.12 | 77.11 | – |
| 5 | F+K2+DINOv2 det-only | ✓ | ✓ |  | ✓ | 66.49 | 86.57 | 74.91 | – |
| 6 | DOCO+K2+DINOv2 |  | ✓ | ✓ | ✓ | 70.69 | 86.28 | 77.39 | – |
| 7 | F+DINOv2 | ✓ |  | ✓ | ✓ | 71.02 | 85.77 | 77.39 | – |
| 8 | F+K2+DINOv2 | ✓ | ✓ | ✓ | ✓ | 71.10 | 86.57 | 77.77 | – |

Catatan: closed-set tidak punya unknown, jadi ablation skor (det-only) tidak berlaku untuk kolom closed-set ACC.
