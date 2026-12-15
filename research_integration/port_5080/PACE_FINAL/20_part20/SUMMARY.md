# PART 20: ringkasan akhir (15 Des 2026)

Menggantikan `PROGRESS.md` (status sementara 14 Des). PREREG `ec37dc1`; amandemen di `../experiment_config.yaml`
(`amendment_A20`, `_eff`, `_x12`, `_x15_report`, `_infra`, `_closed_resize`). Klaim yang boleh/tidak boleh ditulis: `CLAIMS_LEDGER.md`.
Indeks tabel dan figur: `X10_INDEX.md`.

## Status eksperimen

| stage | status | unit | hasil singkat | berkas |
|---|---|---|---|---|
| X0 | COMPLETE | semua gate PASS | parity K2/populasi/mode = 0 | `X0_REPORT.md` |
| X1 | COMPLETE | 36/36 | gain deteksi naik monoton dengan porsi unknown di referensi | `X1_TABLE.md` |
| X2 | COMPLETE | 36/36 | P1 > P2 di ViT-only; di PACE penuh LAION-C **kebalikannya** | `X2_TABLE.md` |
| X3 | COMPLETE | 36/36 | gain K2 ↑ saat pusat target jauh dari pusat known | `X3_TABLE.md` |
| X4 | COMPLETE | 36/36 | energi known/unknown, pasangan | `X4_*.csv`, `F20_4` |
| X5 | COMPLETE | 36/36 stream, GPU 6,96 jam | PACE tetap H tertinggi vs baseline+P1(+K2) | `../21_baselines_p1/` |
| X6 | COMPLETE | 48/48 stream GPU (14 Des 00:44 – 15 Des 02:51, termasuk sela R3) + replay CPU 270 nilai × 3 seed | X6-R1 LOLOS; di r 0,90 tidak ada beda | `../22_ratio_seeds/` |
| X7 | COMPLETE | 36/36 | held-out LAION-C int 1: P1 > P2 | `../23_laion_i1_population/` |
| X8 | COMPLETE | 36/36 | FC jauh di atas K2-diag; FCDIAG = K2-diag | `../24_fc_analysis/`, `F20_5_fc_vs_diag` |
| X9 | COMPLETE | GPU ≈ 1,4 jam | biaya K2 < 1 s/domain dengan 1 thread | `../25_efficiency_rerun/` |
| X10 | COMPLETE | – | T5 diperluas, figur FC vs diag, indeks, ledger, ringkasan ini | `X10_INDEX.md` |
| X12 | **BLOCKED-METHOD** (menunggu) | 0 | kode LU-OSTTA belum rilis; tunggu sampai 5 Jan 2027; PAF-KIP dilepas | `../26_ostta_competitors/AUDIT.md` |
| X13 | COMPLETE seed 1; **IN-C seed 2-3 BLOCKED** (36 unit) | 36/72 | K2+DINO > DINO kecuali DOCO di LAION-C | `../27_baseline_dino/` |
| X14 | COMPLETE | 11 stream | K2 juga menaikkan AUROC DINOv2 beku | `../28_k2_second_backbone/` |
| X15 | COMPLETE | 36/36 | K2 tidak terbukti lebih baik dari centering batch (S-BC) | `../29_posthoc_controls/` |
| X16 | COMPLETE | 36/36 | stabil kecuali sumber 50 gambar | `../30_k2_sensitivity/` |
| closed-set R3 | COMPLETE | 18/18 run | PACE 52,61 rata-rata 5 dataset | `CLOSED_R3.md` |
| X11, X17 | tidak dijalankan | – | opsional, butuh persetujuan peneliti | – |

Tidak ada eksperimen BLOCKED yang dihitung selesai.

## Status aturan §4

| aturan | jenis | hasil | status |
|---|---|---|---|
| X1-R1 IN-C | konfirmatori | +6,64 [+3,72, +9,05], Spearman −1,00, 15/15, p Holm 0,0007 | **LOLOS** |
| X1-R1 LAION-C | konfirmatori | +10,29 [+7,50, +13,52], Spearman −1,00, 18/18, p Holm 0,0007 | **LOLOS** |
| X1-R2 | deskriptif-kuat | V-mu IN-C far − near −1,43 [−4,60, +1,35] (salah arah); V-sd sesuai di kedua benchmark | **GAGAL** |
| X2-R1 | deskriptif | tanda P1 − P2 per mode dilaporkan (`X2_TABLE.md`) | dilaporkan |
| X3-R1 IN-C | konfirmatori | β_A −0,231 [−0,351, −0,059], β_off +0,421 [+0,234, +0,652], p Holm 0,027 | **LOLOS** |
| X3-R1 LAION-C | konfirmatori | β_A −0,214 [−0,437, −0,098], β_off +0,696 [+0,472, +0,799], p Holm 0,0007 | **LOLOS** |
| X3-R2 | eksploratif | IN-C β_A < 0 hanya 1/3 metode; LAION-C 2/3 dan 3/3 | **GAGAL** di IN-C, LOLOS di LAION-C |
| X5-R1 | deskriptif | PACE H 77,69 / 35,03 > baseline terbaik 70,23 / 29,41 | PACE tertinggi |
| X6-R1 | deskriptif-kuat | ΔH r 0,10 +0,40 [+0,14, +0,62]; 0,25 +0,45 [+0,20, +0,72]; 0,50 +0,28 [+0,17, +0,41] | **LOLOS** |
| X7-R1 | konfirmatori | ΔH +0,48 [+0,34, +0,63], 36/36, p Holm 0,0007 | **LOLOS** |
| X8-R1 | deskriptif | FC − diag positif di near dan far, kedua benchmark, F dan PACE (PACE IN-C far CI memuat 0) | dilaporkan |
| X12-R1 | deskriptif | tidak dapat dievaluasi | BLOCKED |
| X13-R1 | eksploratif | positif dengan CI > 0 untuk OSTTA dan EATA-UniEnt; DOCO IN-C +0,27 [+0,21, +0,33], DOCO LAION-C +0,03 [−0,09, +0,13] | sebagian |
| X14-R1 | eksploratif | ΔAUROC IN-C +4,38 [+3,36, +5,43] | **LOLOS** |
| X15-R1 IN-C | konfirmatori | S-K2 − S-BC ΔAUROC +0,57 [+0,01, +1,13], 9/15, p Holm 0,071 | **GAGAL** (Holm) |
| X15-R1 LAION-C | konfirmatori | p 0,65, CI memuat 0 | **GAGAL** |
| X16-R1 | deskriptif | ΔH berubah ≤ 0,09 pada sub-batch 16 kecuali PACE LAION-C (+0,17); sumber 50 nested −0,52 / −0,36 (IN-C), −0,90 (PACE LAION-C) | dilaporkan |

Holm (7 uji): `HOLM.md`. 5 dari 7 lolos; kedua uji X15-R1 gagal.

## Temuan negatif (sama pentingnya)

1. **Disosiasi pusat/skala tidak terbukti** (X1-R2): pusat berperan besar di near-OOD IN-C juga.
2. **K2 tidak terbukti lebih dari centering batch** (X15-R1): S-BC hampir menyamai K2 di far-OOD; keunggulan K2 ada di near-OOD (deskriptif, 2 stream).
3. **All-target bukan yang terbaik**: populasi unknown murni (P7, ORACLE) dan routed-unknown (P3) setara atau lebih baik; "full batch optimal" tidak boleh ditulis.
4. **Di PACE penuh LAION-C, routed-known lebih baik daripada all-target** (ΔH −0,44, 0/18), karena ACC turun.
5. **Keunggulan all-target hilang di r 0,90** (ΔH +0,01, 6/15).
6. **Sumber 50 gambar merusak PACE di LAION-C** (−0,90 H).
7. **X13 DOCO LAION-C**: K2 tidak menambah di atas DOCO+DINO.
8. **Closed-set IN-A**: DINOv2 saja lebih baik daripada PACE.

## Yang masih terbuka

- X12 LU-OSTTA: cek repo mingguan (Selasa); mulai 6 Jan 2027 implementasi ulang dengan amandemen A20-x12b bila kode tetap tidak ada. GPU sebelum 20 Jan 2027.
- Pilihan varian skor tabel utama (−entropi native vs energi) oleh peneliti.
- PART 21 (uji kausal mekanisme populasi) berjalan di branch `part21-theory`; hasilnya tidak mengubah angka PART 20.
