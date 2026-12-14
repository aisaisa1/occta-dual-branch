# X14: K2 pada backbone kedua (DINOv2-L lc frozen, M3) — eksploratif

G-lin sumber: max rel 6.43e-07 (head [1000, 5120], rank 1000); rekonstruksi target max rel 3.64e-15.
Catatan: head DINOv2 lc berdimensi masuk 5120 > 1000 kelas, jadi f = W⁺(L − b) adalah proyeksi fitur ke ruang baris head (bukan fitur asli).
M3 tidak bergantung seed (frozen, urutan sampel sama untuk seed 1–3): unit = stream; CI cluster bootstrap atas stream.

## imagenet_c

| kelompok | M3 ACC/AUROC/H | M3+K2 ACC/AUROC/H | ΔACC [CI] | ΔAUROC [CI] menang | ΔH [CI] menang |
|---|---|---|---|---|---|
| all | 62.21/81.22/69.99 | 63.89/85.60/72.58 | +1.67 [+1.46, +1.86] | +4.38 [+3.36, +5.43] 5/5 | +2.59 [+2.34, +2.95] 5/5 |
| near | 62.21/73.40/67.02 | 64.11/76.60/69.44 | +1.90 [+1.78, +2.01] | +3.20 [+2.78, +3.61] 2/2 | +2.42 [+2.35, +2.49] 2/2 |
| far | 62.21/86.43/71.98 | 63.74/91.60/74.67 | +1.52 [+1.34, +1.71] | +5.17 [+3.99, +6.31] 3/3 | +2.70 [+2.28, +3.30] 3/3 |

## laion_c

| kelompok | M3 ACC/AUROC/H | M3+K2 ACC/AUROC/H | ΔACC [CI] | ΔAUROC [CI] menang | ΔH [CI] menang |
|---|---|---|---|---|---|
| all | 18.72/58.08/24.21 | 21.66/65.12/28.71 | +2.94 [+2.83, +3.04] | +7.04 [+3.16, +10.62] 5/6 | +4.50 [+4.04, +4.95] 6/6 |
| near | 18.72/59.54/24.00 | 21.71/60.12/27.84 | +2.99 [+2.99, +3.00] | +0.58 [-0.56, +1.72] 1/2 | +3.84 [+3.64, +4.03] 2/2 |
| far | 18.72/57.35/24.31 | 21.63/67.63/29.15 | +2.91 [+2.76, +3.06] | +10.28 [+8.81, +11.64] 4/4 | +4.84 [+4.44, +5.11] 4/4 |

X14-R1 (eksploratif, IN-C): ΔAUROC +4.38 [+3.36, +5.43] → CI bawah > 0.
