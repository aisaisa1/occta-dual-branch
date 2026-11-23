# Sistem DINOv2 dengan K2 (RTX 3060, seed 1–3; fusi identik dengan FINAL_SYSTEM_TABLES.md)

Dihasilkan oleh research_integration/dual_backbone/d33_system_k2.py. K2 hanya pada logit ViT-B; logit DINO tidak diubah. Rata-rata ± std antar-seed dari rata-rata per seed atas domain.

## ImageNet-C test (Textures, iNat, SUN, NINCO)

| Sistem | Biaya | ACC | AUROC | H |
|---|---|---|---|---|
| DOCO+DINO | 2,04× | 70.61 ± 0.13 | 90.04 ± 0.15 | 78.94 ± 0.13 |
| DOCO+DINO+K2 | 2,04× | 70.67 ± 0.12 | 90.65 ± 0.14 | 79.23 ± 0.13 |
| F+K2+DINO | ≈2,04× | 71.08 ± 0.05 | 90.87 ± 0.05 | 79.57 ± 0.06 |
| VRDD+DINO | 3,19× | 70.98 ± 0.05 | 91.25 ± 0.11 | 79.64 ± 0.01 |
| VRDD+DINO+K2 | 3,19× | 71.08 ± 0.05 | 91.32 ± 0.11 | 79.74 ± 0.01 |

## ImageNet-C semua 6 aliran

| Sistem | Biaya | ACC | AUROC | H |
|---|---|---|---|---|
| DOCO+DINO | 2,04× | 70.63 ± 0.18 | 85.61 ± 0.10 | 77.07 ± 0.14 |
| DOCO+DINO+K2 | 2,04× | 70.69 ± 0.17 | 86.28 ± 0.12 | 77.39 ± 0.15 |
| F+K2+DINO | ≈2,04× | 71.10 ± 0.06 | 86.57 ± 0.05 | 77.77 ± 0.05 |
| VRDD+DINO | 3,19× | 71.02 ± 0.06 | 86.82 ± 0.06 | 77.78 ± 0.02 |
| VRDD+DINO+K2 | 3,19× | 71.10 ± 0.06 | 86.97 ± 0.06 | 77.90 ± 0.02 |

## LAION-C semua 6 aliran

| Sistem | Biaya | ACC | AUROC | H |
|---|---|---|---|---|
| DOCO+DINO | 2,04× | 25.88 ± 0.23 | 61.67 ± 0.20 | 33.12 ± 0.24 |
| DOCO+DINO+K2 | 2,04× | 26.07 ± 0.24 | 61.84 ± 0.27 | 33.40 ± 0.26 |
| F+K2+DINO | ≈2,04× | 27.35 ± 0.13 | 63.35 ± 0.03 | 34.86 ± 0.15 |
| VRDD+DINO | 3,19× | 27.20 ± 0.14 | 66.52 ± 0.92 | 35.05 ± 0.25 |
| VRDD+DINO+K2 | 3,19× | 27.35 ± 0.13 | 66.57 ± 0.95 | 35.24 ± 0.21 |

## Uji berpasangan (unit aliran × domain, rata-rata seed)

| Kelompok | Perbandingan | metrik | selisih | menang | Wilcoxon p |
|---|---|---|---|---|---|
| ImageNet-C test | VRDD+DINO+K2 − VRDD+DINO | H | +0.10 | 45/60 | 2.2e-06 |
| ImageNet-C test | VRDD+DINO+K2 − VRDD+DINO | ACC | +0.09 | 44/60 | 6.6e-05 |
| ImageNet-C test | VRDD+DINO+K2 − VRDD+DINO | AUROC | +0.07 | 28/60 | 1.2e-01 |
| ImageNet-C test | VRDD+DINO+K2 − DOCO+DINO+K2 | H | +0.51 | 55/60 | 1.6e-09 |
| ImageNet-C test | VRDD+DINO+K2 − DOCO+DINO+K2 | ACC | +0.40 | 48/60 | 8.3e-07 |
| ImageNet-C test | VRDD+DINO+K2 − DOCO+DINO+K2 | AUROC | +0.67 | 51/60 | 1.5e-07 |
| ImageNet-C test | F+K2+DINO − DOCO+DINO | H | +0.63 | 58/60 | 7.3e-11 |
| ImageNet-C test | F+K2+DINO − DOCO+DINO | ACC | +0.47 | 47/60 | 4.0e-07 |
| ImageNet-C test | F+K2+DINO − DOCO+DINO | AUROC | +0.83 | 58/60 | 2.2e-11 |
| ImageNet-C test | VRDD+DINO+K2 − F+K2+DINO | H | +0.17 | 46/60 | 2.9e-05 |
| ImageNet-C test | VRDD+DINO+K2 − F+K2+DINO | ACC | +0.00 | 0/60 | identik |
| ImageNet-C test | VRDD+DINO+K2 − F+K2+DINO | AUROC | +0.45 | 46/60 | 2.1e-05 |
| ImageNet-C semua 6 aliran | VRDD+DINO+K2 − VRDD+DINO | H | +0.13 | 73/90 | 9.9e-11 |
| ImageNet-C semua 6 aliran | VRDD+DINO+K2 − VRDD+DINO | ACC | +0.08 | 68/90 | 1.3e-06 |
| ImageNet-C semua 6 aliran | VRDD+DINO+K2 − VRDD+DINO | AUROC | +0.15 | 46/90 | 2.0e-03 |
| ImageNet-C semua 6 aliran | VRDD+DINO+K2 − DOCO+DINO+K2 | H | +0.51 | 76/90 | 4.1e-11 |
| ImageNet-C semua 6 aliran | VRDD+DINO+K2 − DOCO+DINO+K2 | ACC | +0.41 | 72/90 | 5.6e-10 |
| ImageNet-C semua 6 aliran | VRDD+DINO+K2 − DOCO+DINO+K2 | AUROC | +0.69 | 71/90 | 6.5e-08 |
| ImageNet-C semua 6 aliran | F+K2+DINO − DOCO+DINO | H | +0.70 | 87/90 | 7.8e-16 |
| ImageNet-C semua 6 aliran | F+K2+DINO − DOCO+DINO | ACC | +0.47 | 70/90 | 4.1e-10 |
| ImageNet-C semua 6 aliran | F+K2+DINO − DOCO+DINO | AUROC | +0.96 | 87/90 | 4.4e-16 |
| ImageNet-C semua 6 aliran | VRDD+DINO+K2 − F+K2+DINO | H | +0.13 | 65/90 | 6.5e-04 |
| ImageNet-C semua 6 aliran | VRDD+DINO+K2 − F+K2+DINO | ACC | +0.00 | 0/90 | identik |
| ImageNet-C semua 6 aliran | VRDD+DINO+K2 − F+K2+DINO | AUROC | +0.40 | 65/90 | 2.9e-04 |
| LAION-C semua 6 aliran | VRDD+DINO+K2 − VRDD+DINO | H | +0.18 | 31/36 | 8.6e-05 |
| LAION-C semua 6 aliran | VRDD+DINO+K2 − VRDD+DINO | ACC | +0.15 | 28/36 | 8.9e-04 |
| LAION-C semua 6 aliran | VRDD+DINO+K2 − VRDD+DINO | AUROC | +0.04 | 18/36 | 9.7e-01 |
| LAION-C semua 6 aliran | VRDD+DINO+K2 − DOCO+DINO+K2 | H | +1.84 | 22/36 | 4.5e-03 |
| LAION-C semua 6 aliran | VRDD+DINO+K2 − DOCO+DINO+K2 | ACC | +1.28 | 24/36 | 3.9e-03 |
| LAION-C semua 6 aliran | VRDD+DINO+K2 − DOCO+DINO+K2 | AUROC | +4.72 | 27/36 | 1.6e-04 |
| LAION-C semua 6 aliran | F+K2+DINO − DOCO+DINO | H | +1.74 | 25/36 | 2.3e-03 |
| LAION-C semua 6 aliran | F+K2+DINO − DOCO+DINO | ACC | +1.46 | 25/36 | 1.8e-03 |
| LAION-C semua 6 aliran | F+K2+DINO − DOCO+DINO | AUROC | +1.68 | 22/36 | 1.8e-02 |
| LAION-C semua 6 aliran | VRDD+DINO+K2 − F+K2+DINO | H | +0.38 | 28/36 | 1.8e-03 |
| LAION-C semua 6 aliran | VRDD+DINO+K2 − F+K2+DINO | ACC | +0.00 | 0/36 | identik |
| LAION-C semua 6 aliran | VRDD+DINO+K2 − F+K2+DINO | AUROC | +3.21 | 28/36 | 7.5e-05 |

Parity VRDD+DINO vs FINAL_SYSTEM_TABLES.md (ACC/AUROC/H, 3 kelompok): max |diff| = 0.000 — PASS
