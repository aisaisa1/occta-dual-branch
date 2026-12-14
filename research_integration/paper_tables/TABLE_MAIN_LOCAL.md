# Tabel utama OCTTA: hanya run lokal, skor energy

Dihasilkan `make_table_main_local.py`. † = rata-rata 3 seed; metode beradaptasi lain 1 seed (seed 1). 6 stream OOD. ViDA tidak ada (checkpoint tidak tersedia). Skor baris fusi = energy ViT + energy DINOv2 (masing-masing distandarkan).

| Metode | IN-C ACC | IN-C AUROC | IN-C H | LAION ACC | LAION AUROC | LAION H |
|---|---|---|---|---|---|---|
| ***ViT-B/16, released code*** | | | | | | |
| Source | 51.36 | 68.06 | 57.33 | 6.76 | 53.92 | 11.05 |
| Tent | 26.24 | 50.54 | 27.36 | 0.13 | 49.28 | 0.26 |
| CoTTA | 51.22 | 64.49 | 55.98 | 5.77 | 52.54 | 9.51 |
| EATA | 49.04 | 63.70 | 51.92 | 17.04 | 54.19 | 22.67 |
| SAR | 52.48 | 62.70 | 55.93 | 2.30 | 50.58 | 4.13 |
| OSTTA | 57.08 | 66.94 | 61.00 | 8.33 | 48.78 | 11.99 |
| UniEnt | 60.20 | 77.88 | 67.24 | 18.90 | 60.17 | 26.42 |
| STAMP | 51.56 | 71.63 | 57.86 | 9.48 | 51.67 | 14.08 |
| E-COME | 54.78 | 73.07 | 60.53 | 4.65 | 52.11 | 7.74 |
| S-COME | 41.58 | 64.00 | 45.45 | 0.10 | 50.30 | 0.19 |
| DPCore | 55.83 | 78.16 | 64.65 | 18.76 | 60.23 | 26.78 |
| DOCO | 63.85 | 83.07 | 71.78 | 20.83 | 60.64 | 29.25 |
| ***ViT-B/16, + P1 input normalization*** | | | | | | |
| OSTTA + P1 | 60.67 | 68.30 | 63.94 | 7.42 | 49.45 | 11.00 |
| DPCore + P1 | 59.70 | 81.08 | 68.37 | 20.03 | 60.10 | 28.25 |
| UniEnt + P1 | 61.57 | 78.47 | 68.60 | 19.47 | 60.20 | 27.54 |
| DOCO + P1 † | 65.02 | 83.53 | 72.73 | 22.08 | 60.37 | 30.66 |
| PACE w/o DINOv2 (ours) † | 66.32 | 85.11 | 74.20 | 24.63 | <u>63.99</u> | <u>33.36</u> |
| ***With frozen DINOv2-L*** | | | | | | |
| DINOv2-L | 62.21 | 80.99 | 69.91 | 18.72 | 58.08 | 24.21 |
| DOCO + P1 + DINOv2 † | <u>70.28</u> | <u>85.55</u> | <u>76.84</u> | <u>26.05</u> | 61.96 | 33.32 |
| PACE (ours) † | **70.79** | **86.54** | **77.57** | **27.40** | **64.14** | **35.03** |
