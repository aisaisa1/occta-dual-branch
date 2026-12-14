# X13: fusi DINOv2 PACE pada baseline eksternal (eksploratif)

Gate fusi (A0 logit → M4): max |ΔH| = 0.00e+00 atas 378 domain → PASS.
IN-C dan LAION-C: **seed 1 saja** (IN-C 5 stream konfirmatori, LAION-C 6).
36 unit selesai (3 metode × 2 benchmark × 6 stream). **36 unit BLOCKED: IN-C seed 2-3** (3 metode × 2 seed × 6 stream): loader native
mengambil sampel gambar yang berbeda per seed, sedangkan cache DINOv2 hanya mencakup sampel seed 1. Melengkapinya butuh inferensi
DINOv2-L baru (GPU) atas sampel seed 2-3 pada 6 stream × 15 domain; tidak dijalankan (§1.6).

## imagenet_c — ostta (seed [1], 5 stream)

| sel | skor | ACC | AUROC | H |
|---|---|---|---|---|
| M | native | 57.09 | 70.01 | 62.33 |
| M | energy | 57.09 | 67.61 | 61.32 |
| M+DINO | native | 65.56 | 79.27 | 71.46 |
| M+DINO | energy | 65.56 | 78.41 | 71.12 |
| M+K2 | native | 58.29 | 78.85 | 66.33 |
| M+K2 | energy | 58.29 | 74.11 | 64.37 |
| M+K2+DINO | native | 67.20 | 83.98 | 74.26 |
| M+K2+DINO | energy | 67.20 | 83.89 | 74.20 |

X13-R1 (native): M+K2+DINO − M+DINO ΔH = +2.80 [+2.16, +3.39], menang 5/5

X13-R1 (energy): M+K2+DINO − M+DINO ΔH = +3.08 [+1.88, +4.16], menang 5/5

## imagenet_c — eataunient (seed [1], 5 stream)

| sel | skor | ACC | AUROC | H |
|---|---|---|---|---|
| M | native | 60.69 | 77.43 | 67.53 |
| M | energy | 60.69 | 78.79 | 67.98 |
| M+DINO | native | 68.17 | 83.03 | 74.55 |
| M+DINO | energy | 68.17 | 83.77 | 74.82 |
| M+K2 | native | 61.28 | 81.76 | 69.48 |
| M+K2 | energy | 61.28 | 77.54 | 67.68 |
| M+K2+DINO | native | 68.55 | 85.05 | 75.53 |
| M+K2+DINO | energy | 68.55 | 84.66 | 75.35 |

X13-R1 (native): M+K2+DINO − M+DINO ΔH = +0.99 [+0.80, +1.19], menang 5/5

X13-R1 (energy): M+K2+DINO − M+DINO ΔH = +0.53 [+0.00, +0.91], menang 4/5

## imagenet_c — doco (seed [1], 5 stream)

| sel | skor | ACC | AUROC | H |
|---|---|---|---|---|
| M | native | 63.84 | 82.25 | 71.43 |
| M | energy | 63.84 | 83.54 | 71.90 |
| M+DINO | native | 69.86 | 84.98 | 76.30 |
| M+DINO | energy | 69.86 | 85.85 | 76.65 |
| M+K2 | native | 63.89 | 83.49 | 71.94 |
| M+K2 | energy | 63.89 | 84.74 | 72.38 |
| M+K2+DINO | native | 69.83 | 85.69 | 76.58 |
| M+K2+DINO | energy | 69.83 | 86.60 | 76.93 |

X13-R1 (native): M+K2+DINO − M+DINO ΔH = +0.27 [+0.21, +0.33], menang 5/5

X13-R1 (energy): M+K2+DINO − M+DINO ΔH = +0.28 [+0.21, +0.35], menang 5/5

## laion_c — ostta (seed [1], 6 stream)

| sel | skor | ACC | AUROC | H |
|---|---|---|---|---|
| M | native | 8.33 | 49.43 | 12.11 |
| M | energy | 8.33 | 48.78 | 11.99 |
| M+DINO | native | 15.57 | 55.23 | 19.75 |
| M+DINO | energy | 15.57 | 54.64 | 19.59 |
| M+K2 | native | 11.23 | 58.11 | 17.27 |
| M+K2 | energy | 11.23 | 59.01 | 17.27 |
| M+K2+DINO | native | 20.49 | 59.99 | 26.63 |
| M+K2+DINO | energy | 20.49 | 60.55 | 26.71 |

X13-R1 (native): M+K2+DINO − M+DINO ΔH = +6.88 [+6.24, +7.62], menang 6/6

X13-R1 (energy): M+K2+DINO − M+DINO ΔH = +7.12 [+6.19, +7.99], menang 6/6

## laion_c — eataunient (seed [1], 6 stream)

| sel | skor | ACC | AUROC | H |
|---|---|---|---|---|
| M | native | 18.90 | 59.46 | 26.36 |
| M | energy | 18.90 | 60.17 | 26.42 |
| M+DINO | native | 23.39 | 61.27 | 30.54 |
| M+DINO | energy | 23.39 | 62.36 | 30.70 |
| M+K2 | native | 19.74 | 64.80 | 28.01 |
| M+K2 | energy | 19.74 | 62.80 | 27.49 |
| M+K2+DINO | native | 23.92 | 63.33 | 31.21 |
| M+K2+DINO | energy | 23.92 | 63.16 | 31.14 |

X13-R1 (native): M+K2+DINO − M+DINO ΔH = +0.67 [+0.35, +1.09], menang 6/6

X13-R1 (energy): M+K2+DINO − M+DINO ΔH = +0.44 [+0.11, +0.92], menang 5/6

## laion_c — doco (seed [1], 6 stream)

| sel | skor | ACC | AUROC | H |
|---|---|---|---|---|
| M | native | 20.83 | 58.33 | 28.94 |
| M | energy | 20.83 | 60.64 | 29.25 |
| M+DINO | native | 25.38 | 60.41 | 32.35 |
| M+DINO | energy | 25.38 | 62.08 | 32.63 |
| M+K2 | native | 20.94 | 59.55 | 29.29 |
| M+K2 | energy | 20.94 | 62.11 | 29.63 |
| M+K2+DINO | native | 25.34 | 60.91 | 32.38 |
| M+K2+DINO | energy | 25.34 | 62.58 | 32.66 |

X13-R1 (native): M+K2+DINO − M+DINO ΔH = +0.03 [-0.09, +0.13], menang 4/6

X13-R1 (energy): M+K2+DINO − M+DINO ΔH = +0.03 [-0.08, +0.14], menang 4/6

