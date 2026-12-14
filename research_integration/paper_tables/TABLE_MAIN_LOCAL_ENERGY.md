# Tabel utama OCTTA, skor baseline: energy

Dihasilkan `make_table_main_local.py`. IN-C 5 stream konfirmatori (tanpa Places365), LAION-C 6 stream. † = normalisasi terkoreksi (P1). ± = std H antar 3 seed; baris tanpa ± = 1 seed. DOCO, PACE-ViT, DINOv2-L: energy; baris fusi: energy ViT + DINOv2 terstandar.

| Metode | IN-C ACC | IN-C AUROC | IN-C H | LAION ACC | LAION AUROC | LAION H |
|---|---|---|---|---|---|---|
| ***Released code*** | | | | | | |
| Source | 51.36 | 68.46 | 57.51 | 6.76 | 53.92 | 11.05 |
| EATA | 47.57 | 63.76 | 50.67 | 17.04 | 54.19 | 22.67 |
| OSTTA | 57.09 | 67.61 | 61.32 | 8.33 | 48.78 | 11.99 |
| UniEnt | 60.69 | 78.79 | 67.98 | 18.90 | 60.17 | 26.42 |
| STAMP | 51.77 | 71.98 | 58.04 | 9.48 | 51.67 | 14.08 |
| E-COME | 53.72 | 72.46 | 59.27 | 4.65 | 52.11 | 7.74 |
| DPCore | 55.51 | 78.42 | 64.48 | 18.76 | 60.23 | 26.78 |
| DOCO | 63.84 | 83.54 | 71.90 | 20.83 | 60.64 | 29.25 |
| ***Corrected normalization*** | | | | | | |
| OSTTA† | 60.63 | 68.94 | 64.21 | 7.42 | 49.45 | 11.00 |
| DPCore† | 59.25 | 81.20 | 68.07 | 20.03 | 60.10 | 28.25 |
| UniEnt† | 61.32 | 78.99 | 68.60 | 19.47 | 60.20 | 27.54 |
| DOCO† | 64.94 | 83.96 | 72.80 ± 0.31 | 22.08 | 60.37 | 30.66 ± 1.21 |
| PACE-ViT | 66.32 | 85.69 | 74.38 ± 0.06 | 24.63 | <u>63.99</u> | <u>33.36</u> ± 0.27 |
| ***With frozen DINOv2-L*** | | | | | | |
| DINOv2-L | 62.21 | 81.22 | 69.99 | 18.72 | 58.08 | 24.21 |
| DOCO† + DINOv2 | <u>70.23</u> | <u>85.85</u> | <u>76.90</u> ± 0.19 | <u>26.05</u> | 61.96 | 33.32 ± 0.67 |
| PACE | **70.80** | **86.90** | **77.69** ± 0.05 | **27.40** | **64.14** | **35.03** ± 0.20 |
