# PART 20: status sementara (14 Des 2026; DIGANTIKAN oleh SUMMARY.md 15 Des 2026)

| stage | status | hasil singkat |
|---|---|---|
| X0 | selesai | semua gate PASS |
| X1 | selesai, 36/36 | X1-R1 lolos di IN-C dan LAION-C; **X1-R2 gagal** (disosiasi pusat tidak terbukti di IN-C) |
| X2 | selesai | deskriptif; di PACE penuh LAION-C all-target **lebih buruk** daripada routed-known (ΔH −0,44, 0/18) |
| X3 | selesai | X3-R1 lolos di kedua benchmark; X3-R2: IN-C β_A hanya 1/3 metode (gagal), LAION-C lolos |
| X4 | selesai | `X4_energy.csv`, `X4_pairs.csv`, F20_4 |
| X5 | selesai, 36/36 stream | PACE tetap H tertinggi; P1 menaikkan sebagian besar baseline, tetapi menurunkan OSTTA di LAION-C |
| X6 | GPU berjalan; replay CPU belum ditulis | – |
| X7 | selesai | X7-R1 lolos: ΔH +0,48 [+0,34, +0,63], 36/36 |
| X8 | selesai | FC jauh di atas K2-diag (PACE IN-C ΔH +1,44, LAION-C +0,78, int 1 +1,38), biaya 136 vs 3 ms/batch |
| X9 | selesai | lihat `25_efficiency_rerun/` |
| X10 | belum | menunggu X6 |
| X12 | menunggu | LU-OSTTA sampai 5 Jan 2027 (`amendment_A20_x12`); PAF-KIP dilepas |
| X13 | seed 1 selesai; IN-C seed 2-3 BLOCKED (36 unit) | M+K2+DINO > M+DINO kecuali DOCO di LAION-C (CI memuat 0) |
| X14 | selesai | X14-R1 lolos (eksploratif): ΔAUROC +4,38 [+3,36, +5,43] |
| X15 | selesai | X15-R1 **gagal** di IN-C (Holm) dan LAION-C |
| X16 | selesai | sub-batch 16 hampir tanpa efek di IN-C; sumber 50 gambar (nested) merusak PACE di LAION-C (−0,90 H) |
| X11, X17 | tidak dijalankan | opsional, butuh persetujuan |

Holm: `HOLM.md`. Reboot host 13 Des dan checkpoint: `amendment_A20_infra`.
