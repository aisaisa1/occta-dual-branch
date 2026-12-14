# X3: regresi mekanisme ΔAUROC(F→F+K2) ~ A_mean + ‖μ_mix − μ_known‖ (z-score dalam stream-seed)

| model | β_A [CI] p | β_off [CI] p | domain / stream-seed / cluster | korelasi dalam stream (A, off) | stream-seed tanda sesuai (A<0, off>0) |
|---|---|---|---|---|---|
| X3-R1|imagenet_c | -0.231 [-0.351, -0.059] 0.0090 | +0.421 [+0.234, +0.652] 0.0001 | 225 / 15 / 5 | -0.51, +0.57 | 15, 15 dari 15 |
| desc|imagenet_c|6streams | -0.250 [-0.350, -0.097] 0.0012 | +0.440 [+0.272, +0.653] 0.0001 | 270 / 18 / 6 | -0.54, +0.61 | 18, 18 dari 18 |
| X3-R1|laion_c | -0.214 [-0.437, -0.098] 0.0001 | +0.696 [+0.472, +0.799] 0.0001 | 108 / 18 / 6 | -0.74, +0.86 | 17, 18 dari 18 |
| plugin|ostta|imagenet_c | +0.487 [+0.143, +0.679] 0.0094 | +0.334 [+0.024, +0.494] 0.0094 | 225 / 15 / 5 | +0.23, -0.04 | 4, 7 dari 15 |
| plugin|ostta|laion_c | -0.070 [-0.711, +0.579] 0.8200 | +0.587 [-0.065, +1.250] 0.0818 | 36 / 6 / 6 | -0.62, +0.65 | 6, 6 dari 6 |
| plugin|eataunient|imagenet_c | +0.427 [-0.061, +0.790] 0.0680 | -0.216 [-0.761, +0.139] 0.4702 | 225 / 15 / 5 | +0.62, -0.59 | 1, 0 dari 15 |
| plugin|eataunient|laion_c | +0.584 [-0.072, +0.891] 0.0680 | +0.045 [-0.594, +0.362] 0.8806 | 36 / 6 / 6 | +0.56, -0.24 | 1, 2 dari 6 |
| plugin|doco|imagenet_c | -0.548 [-0.697, -0.238] 0.0002 | +0.077 [-0.157, +0.474] 0.5352 | 225 / 15 / 5 | -0.58, +0.33 | 14, 12 dari 15 |
| plugin|doco|laion_c | -0.693 [-1.586, -0.102] 0.0262 | +0.148 [-0.970, +0.805] 0.6506 | 36 / 6 / 6 | -0.83, +0.79 | 6, 6 dari 6 |

X3-R1 (konfirmatori): imagenet_c: LOLOS syarat CI (p aturan 0.0090); laion_c: LOLOS syarat CI (p aturan 0.0001)
X3-R2 (eksploratif): imagenet_c: β_A<0 pada 1/3, β_off>0 pada 2/3; laion_c: β_A<0 pada 2/3, β_off>0 pada 3/3

Catatan: plug-in IN-C = seed 1-3 (tier B1, B3), LAION = seed 1 saja (tier B2); skor energi; momen sumber A0-matched (PART 10 primer).
Plug-in yang hilang: tidak ada
