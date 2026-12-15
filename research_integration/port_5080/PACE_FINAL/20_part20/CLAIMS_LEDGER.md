# CLAIMS_LEDGER PART 20 (15 Des 2026)

Setiap baris = satu klaim yang **boleh** ditulis di naskah, dengan angka dan berkas sumber. Angka: rata-rata unit stream × seed;
[CI95] = cluster bootstrap atas stream (B 10000, seed 0); menang = unit. IN-C = 5 stream konfirmatori (Places365 = dev). LAION-C = int 3, 6 stream.
Near-OOD hanya 2 stream: CI near deskriptif, jangan ditulis sebagai bukti signifikansi. Label dipakai hanya untuk evaluasi dan arm ORACLE.
Bagian B = klaim yang **tidak** didukung atau tidak boleh ditulis. Bagian C = keterbatasan yang wajib disebut.

## A. Klaim yang didukung

| # | klaim (boleh ditulis) | angka | sumber | status aturan |
|---|---|---|---|---|
| A1 | PACE punya H tertinggi pada OCTTA di IN-C dan LAION-C, 3 seed | H IN-C 77,69 ± 0,05, LAION-C 35,03 ± 0,20; DOCO† 72,80 / 30,66; DOCO†+DINOv2 76,90 / 33,32 | `paper_tables/TABLE_MAIN_LOCAL*.md` (pilih satu varian skor, lihat C6) | deskriptif |
| A2 | K2 (kalibrasi fitur) menaikkan H di atas F tanpa label, di kedua benchmark | ΔH IN-C +0,68 [+0,39, +0,91] 15/15; LAION-C +0,32 [+0,27, +0,36] 18/18 | `X10_T5_population.md` (P1 vs P0) | deskriptif |
| A3 | Populasi all-target (P1) lebih baik daripada routed-known (P2) | ViT-only ΔH IN-C +0,28 [+0,17, +0,41] 15/15; LAION-C +0,13 [+0,08, +0,17] 17/18; held-out LAION-C int 1 +0,48 [+0,34, +0,63] 36/36 | `X2_TABLE.md`, `23_laion_i1_population/TABLE_X7.md` | X7-R1 konfirmatori LOLOS (Holm) |
| A4 | Keunggulan P1 atas P2 berasal dari komposisi, bukan ukuran: subset acak seukuran P2 (P4, P5) hampir sama dengan P1, sedangkan P2 lebih rendah | ΔH vs P1, IN-C: P4 −0,03 [−0,04, −0,02], P2 −0,28 [−0,41, −0,17]; LAION-C: P4 −0,03, P2 −0,13 | `X10_T5_population.md` | deskriptif |
| A5 | Makin banyak unknown di populasi referensi, makin besar gain deteksi K2; referensi known murni merusak AUROC (ORACLE) | V-aff ΔAUROC(λ0) − ΔAUROC(λ1): IN-C +6,64 [+3,72, +9,05] 15/15, LAION-C +10,29 [+7,50, +13,52] 18/18; Spearman −1,00; P6 ΔAUROC vs P0 IN-C −2,76, LAION-C −5,31 | `X1_TABLE.md`, `F20_1_lambda.pdf`, `X10_T5_population.md` | X1-R1 konfirmatori LOLOS (Holm) |
| A6 | Gain K2 per domain makin besar saat pusat target menjauh dari pusat known dan saat skala (A) kecil | β_off IN-C +0,42 [+0,23, +0,65], LAION-C +0,70 [+0,47, +0,80]; β_A −0,23 / −0,21, CI tidak memuat 0 | `X3_TABLE.md` | X3-R1 konfirmatori LOLOS (Holm) |
| A7 | Skala (std) lebih berperan di near-OOD daripada far-OOD | V-sd rentang near − far: IN-C +2,88 [+1,86, +3,91], LAION-C +0,70 [+0,50, +0,99] | `X1_TABLE.md` | bagian X1-R2 (lihat B2) |
| A8 | Keunggulan all-target atas routed-known bertahan di rasio unknown 0,10–0,50 (3 seed); di r 0,90 hilang | ΔH r 0,10 +0,40 [+0,14, +0,62]; 0,25 +0,45 [+0,20, +0,72]; 0,50 +0,28 [+0,17, +0,41]; 0,75 +0,08 [+0,04, +0,16]; 0,90 +0,01 [−0,14, +0,15] 6/15 | `22_ratio_seeds/TABLE_RATIO_SEEDS.md`, `fig_ratio_3seeds.pdf` | X6-R1 LOLOS |
| A9 | K2 tetap menaikkan PACE penuh dan F di semua rasio unknown | PACE − F+DINOv2 ΔH +0,30 s.d. +0,39, 15/15 di tiap r | `22_ratio_seeds/TABLE_RATIO_SEEDS.md` | deskriptif |
| A10 | PACE tetap H tertinggi walau baseline terkuat diberi P1 dan K2; F+K2 (encoder setara, ViT saja) juga di atasnya | baseline terbaik eataunient N+P1+K2: H 70,23 (IN-C) / 29,41 (LAION-C) vs F+K2 74,38 / 33,36, PACE 77,69 / 35,03 | `21_baselines_p1/TABLE_BASELINES_P1.md`, `X5_rules.json` (seed 1 baseline) | X5-R1 deskriptif |
| A11 | K2 sebagai plug-in menaikkan H baseline eksternal | OSTTA N+P1+K2 vs N: ΔH +7,58 [+6,24, +8,95] 5/5 (IN-C, native) | `21_baselines_p1/TABLE_BASELINES_P1.md` | deskriptif |
| A12 | K2 lebih baik daripada skor post-hoc tanpa kalibrasi fitur (energy, MSP, max-logit, temperatur, RunningZ) | S-K2 − S-E ΔAUROC IN-C +1,59 [+1,03, +2,02] 15/15; LAION-C lihat tabel | `29_posthoc_controls/TABLE_X15.md` | deskriptif; lihat B3 |
| A13 | Biaya K2 dapat diabaikan: dengan 1 thread BLAS, PACE ViT-only setara DOCO+P1 | 74,5 ± 0,6 vs 75,3 ± 3,3 s/domain (9.984 gambar); PACE penuh 156,3 vs DOCO+DINOv2 156,8 s; peak allocated sama | `25_efficiency_rerun/TABLE_X9.md` | deskriptif |
| A14 | Closed-set (protokol Resize 256 + CenterCrop): PACE rata-rata 5 dataset tertinggi | 52,61 ± 0,14 vs DOCO+DINOv2 51,63, DOCO+P1 42,60 | `CLOSED_R3.md`, `MANUSCRIPT_DATA.md` (d) | deskriptif; lihat C4 |
| A15 | K2 juga bekerja pada backbone kedua (DINOv2-L beku) | ΔAUROC IN-C +4,38 [+3,36, +5,43] 5/5; LAION-C +7,04 [+3,16, +10,62] 5/6 | `28_k2_second_backbone/TABLE_X14.md` | X14-R1 eksploratif |
| A16 | K2 tidak sensitif terhadap sub-batch 16/32 dan sumber 100/300 gambar (perubahan ΔH ≤ 0,2) | lihat tabel | `30_k2_sensitivity/TABLE_X16.md` | X16-R1 deskriptif; lihat C5 |

Satu kalimat saja (keputusan peneliti 14 Des): A6 (X3), A3 held-out (X7), A16 (X16). Hanya rebuttal/jurnal: X4, X8, X13, X14.

## B. Klaim yang TIDAK didukung (jangan ditulis)

| # | klaim | kenapa | bukti |
|---|---|---|---|
| B1 | "Populasi full batch optimal" | P7 (unknown murni, ORACLE) dan P3 (routed-unknown) ≥ P1; referensi lebih banyak unknown memberi AUROC lebih tinggi | `X10_T5_population.md`, `X1_TABLE.md` |
| B2 | "Pusat (mean) khusus untuk far-OOD, skala khusus untuk near-OOD" (disosiasi) | X1-R2 GAGAL: di IN-C rentang V-mu near (+5,90) ≥ far (+4,47), CI selisih memuat 0. Hanya bagian skala yang sesuai | `X1_TABLE.md`, `X1_rules.json` |
| B3 | "K2 lebih dari sekadar centering" / "K2 mengalahkan semua kontrol post-hoc" secara konfirmatori | X15-R1 GAGAL: S-K2 − S-BC ΔAUROC IN-C +0,57 [+0,01, +1,13], p Holm 0,071; LAION-C p 0,65. Centering batch (S-BC) menyamai K2 di far-OOD | `29_posthoc_controls/TABLE_X15.md`, `HOLM.md` |
| B4 | "Shared-shift recovery" / K2 memulihkan pergeseran bersama known dan unknown | tidak ada uji yang dirancang untuk ini; X1/X3 menunjukkan gain datang dari unknown di populasi, bukan dari pemulihan pergeseran known | `X1_TABLE.md`, `X3_TABLE.md` |
| B5 | "Persistent optimizer adalah sumber gain F" | tidak diuji di PART 20; F vs DOCO+P1 ΔAUROC r 0,50 +0,13 [−0,33, +0,65] (gain F terutama ACC) | `22_ratio_seeds/TABLE_RATIO_SEEDS.md` |
| B6 | "All-target lebih baik di semua kondisi" | r 0,90: ΔH +0,01 [−0,14, +0,15], 6/15; PACE penuh LAION-C: P1 − P2 ΔH −0,44 [−0,54, −0,34], 0/18 | `TABLE_RATIO_SEEDS.md`, `X2_TABLE.md` |
| B7 | Mekanisme K2 "sama" pada metode plug-in | X3-R2 gagal di IN-C (β_A < 0 hanya 1/3 metode) | `X3_TABLE.md` |
| B8 | "PACE lebih baik dari DINOv2 di semua closed-set" | IN-A: DINOv2-only 52,20 vs PACE 47,91; IN-R/Sketch selisih +0,07/+0,21 (tulis "setara") | `CLOSED_R3.md` |
| B9 | Perbandingan dengan LU-OSTTA / PAF-KIP | tidak ada kode resmi; LU-OSTTA menunggu sampai 5 Jan 2027, PAF-KIP dilepas | `26_ostta_competitors/AUDIT.md`, `amendment_A20_x12` |
| B10 | Angka efisiensi 12,24× / 11,90× Tent untuk PACE ViT-only | artefak rebutan thread OpenBLAS | `TABLE_X9.md` |
| B11 | Mekanisme kausal populasi (arah −Δ) | sedang diuji di PART 21 (branch `part21-theory`); sampai selesai, tulis sebagai korelasi/ORACLE saja | `PACE_FINAL/21_theory/` di branch `part21-theory` |

## C. Keterbatasan yang wajib disebut

1. **X12 LU-OSTTA belum dijalankan** (kode belum rilis); PAF-KIP dilepas. Kalau tetap tidak ada pada 20 Jan 2027: tulis sebagai keterbatasan.
2. **X11 (asymmetric shift) dan X17 (non-iid, rasio dinamis) tidak dijalankan** (opsional, butuh persetujuan peneliti). Perilaku pada stream non-iid dan rasio yang berubah tidak diketahui.
3. **X13 IN-C seed 2-3 BLOCKED** (36 unit): cache DINOv2 hanya untuk sampel seed 1 loader native.
4. **Closed-set:** angka DOCO makalah tidak memakai P1 dan IN-L Source berbeda; protokol R3 (Resize 256) dipakai (`amendment_A20_closed_resize`).
5. **Momen sumber:** 50 gambar nested merusak PACE di LAION-C (ΔH −0,90); default memakai momen `source_stats_3060.pt`.
6. **Skor baseline di tabel utama:** dua varian (−entropi native dan energi); peneliti memilih satu, varian lain ditandai tidak dipakai.
7. **Rasio r > 0,50 bukan native** (known dikurangi, A7).
8. **Baseline eksternal (X5, X13) hanya seed 1**; PACE 3 seed.
9. **Near-OOD hanya 2 stream**: CI near deskriptif.
10. **OSTTA kami vs makalah OSTTA:** AUROC kami ~+5 lebih tinggi pada setting yang sama (1 seed), belum dijelaskan.
