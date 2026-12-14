# Tabel utama OCTTA, skor baseline: native

Dihasilkan `make_table_main_local.py`. IN-C 5 stream konfirmatori (tanpa Places365), LAION-C 6 stream. † = normalisasi terkoreksi (P1). ± = std H antar 3 seed; baris tanpa ± = 1 seed. DOCO, PACE-ViT, DINOv2-L: energy; baris fusi: energy ViT + DINOv2 terstandar.

| Metode | IN-C ACC | IN-C AUROC | IN-C H | LAION ACC | LAION AUROC | LAION H |
|---|---|---|---|---|---|---|
| ***Released code*** | | | | | | |
| Source | 51.36 | 70.59 | 58.42 | 6.76 | 52.90 | 11.00 |
| EATA | 47.57 | 65.48 | 51.36 | 17.04 | 54.59 | 22.80 |
| OSTTA | 57.09 | 70.01 | 62.33 | 8.33 | 49.43 | 12.11 |
| UniEnt | 60.69 | 77.43 | 67.53 | 18.90 | 59.46 | 26.36 |
| STAMP | 51.77 | 73.11 | 58.45 | 9.48 | 52.86 | 14.20 |
| E-COME | 53.72 | 73.16 | 59.61 | 4.65 | 51.62 | 7.73 |
| DPCore | 55.51 | 76.63 | 63.88 | 18.76 | 59.03 | 26.64 |
| DOCO | 63.84 | 83.54 | 71.90 | 20.83 | 60.64 | 29.25 |
| ***Corrected normalization*** | | | | | | |
| OSTTA† | 60.63 | 71.43 | 65.30 | 7.42 | 49.30 | 10.99 |
| DPCore† | 59.25 | 79.25 | 67.39 | 20.03 | 58.64 | 28.07 |
| UniEnt† | 61.32 | 77.37 | 68.03 | 19.47 | 59.49 | 27.46 |
| DOCO† | 64.94 | 83.96 | 72.80 ± 0.31 | 22.08 | 60.37 | 30.66 ± 1.21 |
| PACE-ViT | 66.32 | 85.69 | 74.38 ± 0.06 | 24.63 | <u>63.99</u> | <u>33.36</u> ± 0.27 |
| ***With frozen DINOv2-L*** | | | | | | |
| DINOv2-L | 62.21 | 81.22 | 69.99 | 18.72 | 58.08 | 24.21 |
| DOCO† + DINOv2 | <u>70.23</u> | <u>85.85</u> | <u>76.90</u> ± 0.19 | <u>26.05</u> | 61.96 | 33.32 ± 0.67 |
| PACE | **70.80** | **86.90** | **77.69** ± 0.05 | **27.40** | **64.14** | **35.03** ± 0.20 |
