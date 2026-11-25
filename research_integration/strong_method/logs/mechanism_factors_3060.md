# Analisis mekanisme per faktor (RTX 3060, seed 1–3)

Dihasilkan oleh research_integration/port_5080/mechanism_factors.py (CPU, read-only, logit tersimpan). Definisi arm identik dengan tables_part2.py. Δ = komponen − pembanding, rata-rata domain lalu aliran, nilai per domain = rata-rata 3 seed. Uji lintas domain tidak independen penuh (domain berurutan dalam satu aliran); p dibaca sebagai deskriptif.

## ImageNet-C (6 aliran × 15 domain, rata-rata seed)

**Kontrol reproduksi** (rata-rata H atas aliran, harus sama dengan Tabel 1/2 mesin ini): DOCO+P1 72.89, F+K2 74.31, TRIADE 74.57, TRIADE+K2 74.78, DOCO+DINOv2 77.07, F+K2+DINOv2 77.77, TRIADE+DINOv2+K2 77.90

### F1. Jenis korupsi

| Komponen | Metrik | noise | blur | weather | digital | Kruskal–Wallis p |
|---|---|---:|---:|---:|---:|---:|
| optimizer persisten (F − DOCO) | ΔH | +0.10 | +1.29 | +0.71 | +0.63 | 8.84e-05 |
| optimizer persisten (F − DOCO) | ΔAUROC | +0.68 | -0.00 | -0.45 | -0.28 | 0.0153 |
| optimizer persisten (F − DOCO) | ΔACC | -0.21 | +1.87 | +1.52 | +1.19 | 3.45e-09 |
| kalibrasi K2 (F+K2 − F) | ΔH | +0.94 | +0.49 | +0.73 | +0.70 | 0.00243 |
| kalibrasi K2 (F+K2 − F) | ΔAUROC | +2.31 | +1.16 | +1.67 | +1.56 | 0.000799 |
| kalibrasi K2 (F+K2 − F) | ΔACC | +0.08 | +0.08 | -0.01 | +0.07 | 0.00267 |
| skor PO_LR_ALL (TRIADE − F) | ΔH | +1.26 | +0.78 | +0.97 | +0.92 | 0.103 |
| skor PO_LR_ALL (TRIADE − F) | ΔAUROC | +3.48 | +2.22 | +2.42 | +2.53 | 0.122 |
| skor PO_LR_ALL (TRIADE − F) | ΔACC | +0.00 | +0.00 | +0.00 | +0.00 | – |
| fusi DINOv2 (F+K2+DINOv2 − F+K2) | ΔH | +3.24 | +3.70 | +3.24 | +3.62 | 0.0637 |
| fusi DINOv2 (F+K2+DINOv2 − F+K2) | ΔAUROC | +1.14 | +0.98 | +1.91 | +1.66 | 0.241 |
| fusi DINOv2 (F+K2+DINOv2 − F+K2) | ΔACC | +4.41 | +5.05 | +4.08 | +4.84 | 0.0389 |
| sistem penuh (TRIADE+DINOv2+K2 − DOCO) | ΔH | +4.56 | +5.66 | +4.73 | +4.99 | 0.0343 |
| sistem penuh (TRIADE+DINOv2+K2 − DOCO) | ΔAUROC | +4.92 | +2.64 | +3.34 | +3.15 | 0.0616 |
| sistem penuh (TRIADE+DINOv2+K2 − DOCO) | ΔACC | +4.28 | +7.00 | +5.59 | +6.10 | 0.00759 |
| pergeseran statistik fitur (F, sebelum K2) | mean shift |μ−μ_src|/σ_src | 0.094 | 0.085 | 0.086 | 0.084 | |
| | log(σ/σ_src) | +0.017 | -0.024 | +0.018 | +0.008 | |

Spearman (n=90 domain×aliran) mean shift vs gain K2: ΔAUROC ρ=-0.20 (p=0.056), ΔACC ρ=-0.07 (p=0.515)

Spearman (n=90 domain×aliran) |log σ ratio| vs gain K2: ΔAUROC ρ=-0.06 (p=0.557), ΔACC ρ=-0.03 (p=0.761)

### F2. Sumber OOD

| Aliran | dekat? | AUROC DINOv2-L | ΔH optimizer persisten | ΔH kalibrasi K2 | ΔH skor PO_LR_ALL | ΔH fusi DINOv2 | ΔH sistem penuh | ΔAUROC K2 | ΔAUROC DINO |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Places.–C | tidak | 80.02 | +0.30 | +0.94 | +2.40 | +3.62 | +5.67 | +2.16 | +2.35 |
| Texture–C | tidak | 81.55 | +0.18 | +0.72 | +1.08 | +3.28 | +4.31 | +1.84 | +0.80 |
| iNatur.–C | tidak | 92.16 | +1.10 | +0.20 | +0.45 | +3.47 | +4.88 | +0.53 | +0.38 |
| SUN–C | tidak | 86.00 | +0.89 | +0.59 | +1.20 | +3.24 | +5.06 | +1.60 | +0.14 |
| SSB-H.–C | ya | 68.31 | +1.17 | +0.99 | -0.32 | +3.41 | +4.88 | +1.93 | +2.41 |
| NINCO–C | ya | 78.98 | +0.67 | +0.75 | +0.98 | +3.77 | +5.28 | +1.75 | +2.58 |
| rata-rata dekat (SSB-H, NINCO) | | | +0.92 | +0.87 | +0.33 | +3.59 | +5.08 | | |
| rata-rata jauh (4 lainnya) | | | +0.62 | +0.61 | +1.28 | +3.40 | +4.98 | | |

### F3. Proporsi unknown (simulasi post-hoc; adaptasi ViT tetap 1:1)

| fraksi unknown | DOCO+P1 AUROC / H | F AUROC / H | F+K2 AUROC / H | DOCO+DINOv2 AUROC / H | F+K2+DINOv2 AUROC / H | TRIADE+DINOv2+K2 AUROC / H | gain K2 ΔAUROC | sistem penuh − DOCO ΔH |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.10 | 83.57 / 72.90 | 83.51 / 73.62 | 82.73 / 73.35 | 85.69 / 77.10 | 85.35 / 77.23 | 86.67 / 77.73 | -0.79 | +4.84 |
| 0.25 | 83.59 / 72.90 | 83.52 / 73.62 | 83.81 / 73.79 | 85.69 / 77.10 | 85.92 / 77.48 | 86.83 / 77.82 | +0.29 | +4.91 |
| 0.50 (utama) | 83.55 / 72.89 | 83.49 / 73.61 | 85.12 / 74.31 | 85.61 / 77.07 | 86.57 / 77.77 | 86.97 / 77.90 | +1.64 | +5.01 |
| 0.75 | 83.52 / 72.90 | 83.46 / 73.60 | 86.07 / 74.67 | 85.58 / 77.06 | 87.06 / 77.99 | 87.14 / 77.99 | +2.60 | +5.08 |

### F4. Urutan domain

| posisi | domain | ΔH optimizer persisten | ΔH kalibrasi K2 | ΔH skor PO_LR_ALL | ΔH fusi DINOv2 | ΔH sistem penuh |
|---:|---|---:|---:|---:|---:|---:|
| 0 | gaussian_noise | +0.25 | +1.44 | +1.51 | +3.13 | +5.14 |
| 1 | shot_noise | -0.04 | +0.70 | +1.14 | +2.88 | +3.79 |
| 2 | impulse_noise | +0.08 | +0.67 | +1.13 | +3.73 | +4.76 |
| 3 | defocus_blur | +1.50 | +0.43 | +0.65 | +5.08 | +7.23 |
| 4 | glass_blur | +0.59 | +0.47 | +0.71 | -0.82 | +0.38 |
| 5 | motion_blur | +1.84 | +0.48 | +0.89 | +5.70 | +8.24 |
| 6 | zoom_blur | +1.23 | +0.56 | +0.87 | +4.82 | +6.79 |
| 7 | snow | +1.53 | +0.60 | +0.64 | +5.34 | +7.48 |
| 8 | frost | +0.59 | +0.67 | +0.98 | +2.19 | +3.51 |
| 9 | fog | +0.87 | +0.71 | +1.00 | +2.75 | +4.47 |
| 10 | brightness | -0.17 | +0.94 | +1.26 | +2.69 | +3.47 |
| 11 | contrast | +0.24 | +0.75 | +1.39 | +5.54 | +6.78 |
| 12 | elastic_transform | +0.83 | +0.65 | +0.44 | +0.58 | +1.80 |
| 13 | pixelate | +0.94 | +0.69 | +0.80 | +4.43 | +6.08 |
| 14 | jpeg_compression | +0.50 | +0.71 | +1.06 | +3.93 | +5.29 |
Spearman posisi vs ΔH: optimizer persisten ρ=+0.08 (p=0.771), awal +0.48 vs akhir +0.47; kalibrasi K2 ρ=+0.24 (p=0.390), awal +0.74 vs akhir +0.75; skor PO_LR_ALL ρ=-0.18 (p=0.524), awal +1.03 vs akhir +0.99; fusi DINOv2 ρ=-0.01 (p=0.970), awal +2.80 vs akhir +3.43; sistem penuh ρ=-0.06 (p=0.840), awal +4.26 vs akhir +4.68. Posisi terkonfound dengan jenis korupsi karena urutan tetap.

Di dalam domain (batch 20% pertama vs 20% terakhir):

| Komponen | ΔACC awal | ΔACC akhir | ΔAUROC awal | ΔAUROC akhir |
|---|---:|---:|---:|---:|
| optimizer persisten (F − DOCO) | +1.16 | +1.15 | -0.36 | -0.06 |
| kalibrasi K2 (F+K2 − F) | +0.19 | -0.01 | +1.96 | +1.53 |
| sistem penuh − DOCO | +6.86 | +5.33 | +4.05 | +3.04 |

### F5. Sifat representasi (ruang fitur K2, aliran F)

| Statistik | sebelum K2 | sesudah K2 | Spearman (sebelum) vs ΔAUROC K2 | Spearman (perubahan) vs ΔAUROC K2 |
|---|---:|---:|---:|---:|
| mean shift |μ−μ_src|/σ_src | 0.087 | 0.004 | ρ=-0.20 (p=0.056) | ρ=+0.23 (p=0.030) |
| log(σ/σ_src) | 0.004 | 0.013 | ρ=+0.78 (p=0.000) | ρ=-0.78 (p=0.000) |
| mean |korelasi fitur| | 0.042 | 0.042 | ρ=-0.35 (p=0.001) | ρ=+0.08 (p=0.481) |
| margin top-1 known | 2.772 | 2.819 | ρ=+0.15 (p=0.153) | ρ=-0.77 (p=0.000) |
| margin top-1 unknown | 1.400 | 1.384 | ρ=+0.61 (p=0.000) | ρ=-0.78 (p=0.000) |
| selisih margin known−unknown | 1.372 | 1.435 | ρ=-0.35 (p=0.001) | ρ=-0.74 (p=0.000) |
| separasi energi d′ (label, offline) | 1.637 | 1.767 | ρ=-0.53 (p=0.000) | ρ=+0.42 (p=0.000) |
| korelasi rank skor ViT–DINO | 0.637 | 0.649 | ρ=-0.32 (p=0.002) | ρ=+0.64 (p=0.000) |

n = 90 pasangan domain×aliran (rata-rata seed). d′ dan AUROC hampir tautologis; statistik tanpa label (shift, σ, korelasi, margin, korelasi skor) adalah yang informatif.

## LAION-C (6 aliran × 6 domain, rata-rata seed)

**Kontrol reproduksi** (rata-rata H atas aliran, harus sama dengan Tabel 1/2 mesin ini): DOCO+P1 30.47, F+K2 33.05, TRIADE 33.12, TRIADE+K2 33.31, DOCO+DINOv2 33.12, F+K2+DINOv2 34.86, TRIADE+DINOv2+K2 35.24

### F1. Jenis korupsi

| Komponen | Metrik | mosaic | vertical_lines | glitched | luminance | geometric_shapes | sticker | Kruskal–Wallis p |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| optimizer persisten (F − DOCO) | ΔH | +1.84 | +4.97 | +7.91 | +4.75 | -4.21 | -2.00 | 2.43e-05 |
| optimizer persisten (F − DOCO) | ΔAUROC | +4.26 | +4.26 | +4.81 | +3.57 | -2.08 | -2.45 | 0.00178 |
| optimizer persisten (F − DOCO) | ΔACC | +1.21 | +4.22 | +7.94 | +4.78 | -2.73 | -1.15 | 6.93e-06 |
| kalibrasi K2 (F+K2 − F) | ΔH | +0.49 | +0.41 | +0.64 | +0.56 | +0.08 | +0.06 | 9.1e-05 |
| kalibrasi K2 (F+K2 − F) | ΔAUROC | +1.39 | +1.16 | +1.85 | +1.75 | -0.29 | +0.02 | 0.000114 |
| kalibrasi K2 (F+K2 − F) | ΔACC | +0.27 | +0.18 | +0.16 | +0.09 | +0.05 | +0.04 | 0.00104 |
| skor PO_LR_ALL (TRIADE − F) | ΔH | +0.33 | +0.71 | +1.60 | -0.07 | +0.02 | +0.00 | 0.0751 |
| skor PO_LR_ALL (TRIADE − F) | ΔAUROC | +3.89 | +5.73 | +7.65 | +1.13 | +1.69 | +0.00 | 0.323 |
| skor PO_LR_ALL (TRIADE − F) | ΔACC | +0.00 | +0.00 | +0.00 | +0.00 | +0.00 | +0.00 | – |
| fusi DINOv2 (F+K2+DINOv2 − F+K2) | ΔH | -12.06 | -6.65 | +1.95 | +18.96 | +15.61 | -6.97 | 4.1e-06 |
| fusi DINOv2 (F+K2+DINOv2 − F+K2) | ΔAUROC | -6.03 | -10.99 | +1.48 | +9.44 | +4.84 | +2.75 | 8.58e-05 |
| fusi DINOv2 (F+K2+DINOv2 − F+K2) | ΔACC | -9.66 | -5.10 | +1.86 | +22.78 | +11.29 | -3.82 | 2.98e-06 |
| sistem penuh (TRIADE+DINOv2+K2 − DOCO) | ΔH | -9.57 | -0.62 | +11.51 | +24.26 | +11.92 | -8.90 | 6.25e-06 |
| sistem penuh (TRIADE+DINOv2+K2 − DOCO) | ΔAUROC | +3.15 | -0.60 | +12.48 | +15.04 | +7.05 | +1.89 | 0.00248 |
| sistem penuh (TRIADE+DINOv2+K2 − DOCO) | ΔACC | -8.17 | -0.70 | +9.96 | +27.66 | +8.62 | -4.94 | 3.92e-06 |
| pergeseran statistik fitur (F, sebelum K2) | mean shift |μ−μ_src|/σ_src | 0.110 | 0.086 | 0.080 | 0.075 | 0.082 | 0.062 | |
| | log(σ/σ_src) | +0.005 | +0.019 | +0.026 | +0.026 | -0.037 | -0.019 | |

Spearman (n=36 domain×aliran) mean shift vs gain K2: ΔAUROC ρ=+0.30 (p=0.071), ΔACC ρ=+0.67 (p=0.000)

Spearman (n=36 domain×aliran) |log σ ratio| vs gain K2: ΔAUROC ρ=+0.01 (p=0.952), ΔACC ρ=-0.09 (p=0.586)

### F2. Sumber OOD

| Aliran | dekat? | AUROC DINOv2-L | ΔH optimizer persisten | ΔH kalibrasi K2 | ΔH skor PO_LR_ALL | ΔH fusi DINOv2 | ΔH sistem penuh | ΔAUROC K2 | ΔAUROC DINO |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Places.–C | tidak | 53.67 | +1.92 | +0.44 | +0.42 | +0.63 | +3.28 | +1.13 | -1.29 |
| Texture–C | tidak | 50.01 | +3.33 | +0.26 | +0.81 | +1.26 | +5.61 | +0.38 | -4.47 |
| iNatur.–C | tidak | 66.85 | +4.40 | +0.30 | +1.28 | +3.82 | +9.44 | +1.07 | +1.62 |
| SUN–C | tidak | 58.87 | +2.04 | +0.51 | +0.78 | +1.55 | +4.81 | +1.51 | -0.57 |
| SSB-H.–C | ya | 58.42 | -0.51 | +0.36 | -0.21 | +1.49 | +1.24 | +0.82 | +3.33 |
| NINCO–C | ya | 60.67 | +2.09 | +0.36 | -0.47 | +2.08 | +4.23 | +0.96 | +2.88 |
| rata-rata dekat (SSB-H, NINCO) | | | +0.79 | +0.36 | -0.34 | +1.78 | +2.73 | | |
| rata-rata jauh (4 lainnya) | | | +2.92 | +0.38 | +0.82 | +1.82 | +5.78 | | |

### F3. Proporsi unknown (simulasi post-hoc; adaptasi ViT tetap 1:1)

| fraksi unknown | DOCO+P1 AUROC / H | F AUROC / H | F+K2 AUROC / H | DOCO+DINOv2 AUROC / H | F+K2+DINOv2 AUROC / H | TRIADE+DINOv2+K2 AUROC / H | gain K2 ΔAUROC | sistem penuh − DOCO ΔH |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.10 | 60.13 / 30.48 | 62.11 / 32.68 | 59.07 / 32.34 | 61.53 / 33.11 | 60.52 / 34.27 | 65.56 / 35.04 | -3.04 | +4.56 |
| 0.25 | 60.12 / 30.48 | 62.09 / 32.68 | 60.65 / 32.63 | 61.67 / 33.12 | 61.68 / 34.49 | 66.08 / 35.11 | -1.45 | +4.63 |
| 0.50 (utama) | 60.06 / 30.47 | 62.12 / 32.68 | 63.10 / 33.05 | 61.67 / 33.12 | 63.35 / 34.86 | 66.57 / 35.24 | +0.98 | +4.77 |
| 0.75 | 59.98 / 30.53 | 62.13 / 32.75 | 65.12 / 33.40 | 61.88 / 33.27 | 65.06 / 35.26 | 67.54 / 35.48 | +2.99 | +4.95 |

### F4. Urutan domain

| posisi | domain | ΔH optimizer persisten | ΔH kalibrasi K2 | ΔH skor PO_LR_ALL | ΔH fusi DINOv2 | ΔH sistem penuh |
|---:|---|---:|---:|---:|---:|---:|
| 0 | mosaic | +1.84 | +0.49 | +0.33 | -12.06 | -9.57 |
| 1 | vertical_lines | +4.97 | +0.41 | +0.71 | -6.65 | -0.62 |
| 2 | glitched | +7.91 | +0.64 | +1.60 | +1.95 | +11.51 |
| 3 | luminance | +4.75 | +0.56 | -0.07 | +18.96 | +24.26 |
| 4 | geometric_shapes | -4.21 | +0.08 | +0.02 | +15.61 | +11.92 |
| 5 | sticker | -2.00 | +0.06 | +0.00 | -6.97 | -8.90 |
Spearman posisi vs ΔH: optimizer persisten ρ=-0.54 (p=0.266), awal +3.41 vs akhir -3.10; kalibrasi K2 ρ=-0.54 (p=0.266), awal +0.45 vs akhir +0.07; skor PO_LR_ALL ρ=-0.60 (p=0.208), awal +0.52 vs akhir +0.01; fusi DINOv2 ρ=+0.37 (p=0.468), awal -9.36 vs akhir +4.32; sistem penuh ρ=+0.37 (p=0.468), awal -5.09 vs akhir +1.51. Posisi terkonfound dengan jenis korupsi karena urutan tetap.

Di dalam domain (batch 20% pertama vs 20% terakhir):

| Komponen | ΔACC awal | ΔACC akhir | ΔAUROC awal | ΔAUROC akhir |
|---|---:|---:|---:|---:|
| optimizer persisten (F − DOCO) | +2.94 | +1.72 | +2.22 | +1.93 |
| kalibrasi K2 (F+K2 − F) | +0.21 | +0.07 | +1.23 | +0.95 |
| sistem penuh − DOCO | +7.97 | +3.89 | +6.85 | +6.31 |

### F5. Sifat representasi (ruang fitur K2, aliran F)

| Statistik | sebelum K2 | sesudah K2 | Spearman (sebelum) vs ΔAUROC K2 | Spearman (perubahan) vs ΔAUROC K2 |
|---|---:|---:|---:|---:|
| mean shift |μ−μ_src|/σ_src | 0.082 | 0.007 | ρ=+0.30 (p=0.071) | ρ=-0.40 (p=0.017) |
| log(σ/σ_src) | 0.003 | 0.018 | ρ=+0.75 (p=0.000) | ρ=-0.74 (p=0.000) |
| mean |korelasi fitur| | 0.048 | 0.048 | ρ=-0.06 (p=0.730) | ρ=+0.01 (p=0.931) |
| margin top-1 known | 1.526 | 1.547 | ρ=+0.74 (p=0.000) | ρ=-0.70 (p=0.000) |
| margin top-1 unknown | 1.309 | 1.326 | ρ=+0.33 (p=0.049) | ρ=-0.77 (p=0.000) |
| selisih margin known−unknown | 0.217 | 0.221 | ρ=+0.84 (p=0.000) | ρ=+0.59 (p=0.000) |
| separasi energi d′ (label, offline) | 0.458 | 0.499 | ρ=+0.74 (p=0.000) | ρ=+0.98 (p=0.000) |
| korelasi rank skor ViT–DINO | 0.097 | 0.106 | ρ=+0.38 (p=0.023) | ρ=+0.44 (p=0.008) |

n = 36 pasangan domain×aliran (rata-rata seed). d′ dan AUROC hampir tautologis; statistik tanpa label (shift, σ, korelasi, margin, korelasi skor) adalah yang informatif.
