# PART 22 v1: dari mekanisme oracle ke estimator tanpa label (ringkasan)

15 Des 2026, RTX 5080 host, CPU saja (nice 19, 2 thread, satu proses; GPU tidak dipakai). Branch `part22-method` (tidak di-merge).
PREREG `PREREG_PART22.md` (commit `4d7fb71`, sebelum angka G1); amandemen A22-0 dan A22-sel (`ff569a1`, sebelum angka test).
Semua stage COMPLETE; tidak ada BLOCKED. Waktu CPU total ≈ 3,6 jam (RUNLOG.tsv); load 1 menit selama run 1,5–2,1 dari 24 core.

## Status aturan

| ID | Aturan | Hasil | Status |
|---|---|---|---|
| Q1 IN-C | top50\|S − P1, ΔH > 0, CI bawah > 0 (5 stream) | +0,063 [−0,034; +0,118], 12/15 menang, p Holm 0,16 | **GAGAL** |
| Q1 LAION-C | sama, LAION-C int 3 (6 stream) | +0,083 [−0,009; +0,181], 12/18, p Holm 0,16 | **GAGAL** |
| Q2 | HC_AUROC far ≥ 0,30 | IN-C 0,17; LAION-C 0,15 | **GAGAL** |
| Q3 | closed-set ΔACC ≥ −0,10 dan r 0,10 ΔH ≥ −0,10 | closed +0,09 (5 dataset); r 0,10 +0,27 (seed 1, 5 stream) | LOLOS |
| Q4 | held-out LAION-C int 1: CI bawah > 0, ≥ 12/18 | +0,231 [+0,100; +0,377], 15/18, p Holm 5e-4 | LOLOS |
| Q5 IN-C | D_MSP far > 0, CI bawah > 0 | +3,88 [+1,66; +5,82], 9/9, p Holm 5e-4 | LOLOS |
| Q5 LAION-C | sama | +4,56 [+2,82; +6,35], 12/12, p Holm 5e-4 | LOLOS |
| Q6 | median r_u < 0,5 dan median cos > 0,7 (far, kedua benchmark) | r_u 2,97 / 1,10; cos 0,67 / 0,80 | **GAGAL** |
| Q7 | Dual − Single (deskriptif) | top50: ΔH +0,031 IN-C, +0,011 LAION-C; ΔACC +0,043 / +0,008 | dilaporkan |
| Q8 | transfer PACE penuh dan plug-in (eksploratif) | lihat T1 | dilaporkan |

Holm atas 5 uji (Q1 ×2, Q4, Q5 ×2): `Q_STATUS.json`. **Karena Q1 gagal, E-topq 50 tidak boleh dijadikan metode** (PREREG §4).
Tidak ada konfigurasi lain di grid yang memenuhi syarat Q1 di kedua benchmark sekalipun dibaca deskriptif (top50|D lolos di IN-C
+0,094 [+0,023; +0,141] tetapi tidak di LAION-C +0,094 [−0,010; +0,200]); ini dilaporkan, bukan dipilih ulang.

Gate: G-ref selisih 0 (363 domain M1 vs checkpoint PART 21), G-N1 0 (378 domain), G-P3 1,4e-14, G-lam0 0, G-ref-i1 2,8e-14 (vs X7),
G-PACE 0 (vs 01_main M5), G-plug 2,8e-14 (vs PART 10 M+K2); G-head/G-lin plug-in = PART 10 (OSTTA, EATA-UniEnt, DOCO valid).

## Per stage

**G1 (geometri, `G1_geometry.csv`, `F22_1_geometry`).** Hipotesis penyatu "unknown duduk di μ_S sehingga Δ ≈ −δ" **ditolak**.
Median far: ‖μ_u − μ_S‖/‖δ‖ = 2,97 (IN-C) dan 1,10 (LAION-C), jadi unknown lebih jauh dari μ_S daripada known. Di ruang JW,
82 % (IN-C) dan 57 % (LAION-C) proyeksi Δ berasal dari μ_u − μ_S, bukan dari −δ. cos(JWΔ, −JWδ) 0,67 / 0,80 (LAION-C lolos ambang 0,7,
IN-C tidak): arahnya searah sebagian, tetapi besarnya tidak. Entropi logit di μ_u justru sedikit **lebih rendah** daripada di μ_k (H(μ_u) > H(μ_k) di 0/225 baris IN-C dan 17/108 baris LAION-C);
semua di atas 0,99, jadi "logit datar di rata-rata" berlaku untuk keduanya dan tidak membedakan.

**N1 (norma logit, `N1_summary.csv`).** Efek −Δ tidak khusus energi: D far MSP +3,88 / +4,56, max-logit +5,27 / +6,97, energi +6,73 /
+11,33 (semua 9/9 dan 12/12; near 30/30 dan 12/12). R3 (w1 − w0) juga positif untuk MSP (+6,35 / +10,61) dan max-logit. Tetapi
penjelasan norma **tidak tertutup penuh**: −Δ (a 1) menurunkan rata-rata ‖ℓ‖ unknown (−1,95 IN-C, −0,97 LAION-C) dan menaikkan known
(+1,34 / +0,81), sedangkan arah acak menaikkan keduanya kira-kira sama (IN-C +1,5 / +1,6; LAION-C +0,9 / +0,9). Jadi sebagian efek bekerja lewat norma relatif;
MSP (yang tidak hanya membaca norma) tetap naik, sehingga norma bukan satu-satunya jalur.

**M1 (estimator, `M1_dev.csv`, `M1_summary.csv`, `F22_2_headroom`).** Dev (Places365 s1): top50|S +0,44 di atas P1 (terpilih).
Test, ΔH vs P1 (all; IN-C 15 unit, LAION-C 18 unit):

| konfigurasi | IN-C ΔH [CI] | LAION-C ΔH [CI] | IN-C ΔAUROC | LAION-C ΔAUROC | pangsa unknown referensi |
|---|---|---|---|---|---|
| E-rej S | −0,01 [−0,15; +0,10] | +0,02 [−0,01; +0,05] | −0,02 | −0,24 | 0,69 / 0,53 |
| E-lam 0,25 S | +0,01 | −0,00 | +0,04 | −0,12 | – |
| E-lam 0,5 S | −0,01 | −0,03 | −0,03 | −0,04 | – |
| E-topq 25 S | **−0,35 [−0,47; −0,27]** | −0,02 | −0,75 | +0,11 | 0,87 / 0,65 |
| **E-topq 50 S (terpilih)** | +0,06 [−0,03; +0,12] | +0,08 [−0,01; +0,18] | +0,24 | +0,45 | 0,77 / 0,60 |
| E-topq 50 D | +0,09 [+0,02; +0,14] | +0,09 [−0,01; +0,20] | +0,24 | +0,45 | |
| P7 ORACLE S | +0,90 | +0,60 | +2,37 | +4,37 | 1,00 |

HC_AUROC far terpilih 0,17 (IN-C) dan 0,15 (LAION-C); HC_H all 0,07 dan 0,14. Estimator menutup ≈ 1/6 jarak AUROC ke oracle.
Far IN-C ΔH +0,025 (6/9), near IN-C +0,12 (tanda 24/30, p 0,001); LAION-C far +0,13 [+0,02; +0,25] 9/12, near −0,01 (5/12).

**S1 (keamanan, `S1_closedset.csv`, `S1_ratio.csv`).** Closed-set ΔACC top50|S: IN-C +0,03, IN-L +0,03, IN-A +0,07, IN-R +0,22,
Sketch +0,12 (rata-rata +0,09). Rasio unknown (IN-C 5 stream, X6 lengkap untuk seed 1–3, jadi ketiga seed dipakai):

| r | ΔH seed 1 | ΔH seed 1–3 [CI] | ΔACC | pangsa unknown top-50 % | ukuran rejected (unknown share) |
|---|---|---|---|---|---|
| 0,10 | +0,27 | +0,24 [+0,06; +0,44] | +0,04 | 0,17 | 28,6 (0,18) |
| 0,25 | +0,26 | +0,26 [+0,10; +0,42] | +0,01 | 0,42 | 30,0 (0,41) |
| 0,50 | +0,06 | +0,06 [−0,03; +0,12] | −0,04 | 0,77 | 33,0 (0,69) |
| 0,75 | −0,21 | **−0,22 [−0,37; −0,09]** | −0,07 | 0,93 | 36,4 (0,87) |
| 0,90 | −0,29 | **−0,27 [−0,48; −0,10]** | −0,04 | 0,98 | 37,1 (0,95) |

Q3 lolos karena hanya menguji r 0,10, tetapi **pada rasio unknown tinggi estimator merugikan H**, padahal P7 oracle tetap positif
(+0,49 dan +0,33). Ini temuan negatif utama untuk keamanan.

**H1 (held-out LAION-C int 1, `H1_heldout.csv`).** top50|S − P1: ΔH +0,23 [+0,10; +0,38], 15/18 menang (Q4 LOLOS).

**T1 (transfer, eksploratif, `T1_transfer.csv`).** PACE penuh (DINOv2 fusi, top50|S menggantikan K2): ΔH IN-C +0,10 [+0,03; +0,16]
14/15, LAION-C int 3 +0,27 [+0,15; +0,43] 16/18, int 1 +0,18 [+0,11; +0,27] 18/18. Plug-in (vs M+K2): OSTTA IN-C +0,70 (15/15)
tetapi LAION-C −0,33 (0/6); EATA-UniEnt +0,55 (15/15) dan +0,19 (5/6); DOCO +0,11 (12/15, CI menyentuh 0) dan +0,13 (5/6).
Tanda tidak seragam antar metode dan benchmark; LAION-C plug-in hanya seed 1 (6 unit).

## Temuan negatif

1. Q1 gagal di kedua benchmark; Q2 gagal (HC ≈ 0,15–0,17, jauh di bawah 0,30).
2. Hipotesis penyatu G1 ditolak: unknown jauh dari μ_S, Δ didominasi μ_u − μ_S.
3. Estimator energi merugikan pada rasio unknown ≥ 0,75 (CI di bawah 0, 3 seed).
4. E-topq 25 merugikan IN-C (−0,35, 0/15) walaupun pangsa unknown referensinya paling tinggi (0,87). Kemurnian unknown saja tidak
   cukup: sampel energi terendah adalah ekor distribusi unknown, bukan rata-ratanya, sehingga mean referensi bergeser melewati μ_u.
5. E-rej (= E4 P3, sudah terlihat) dan E-lam nol atau negatif; router DOCO tidak memberi referensi yang berguna.
6. Penjelasan norma logit tidak tertutup penuh (N1).
7. Plug-in OSTTA LAION-C negatif (0/6).

## Apa artinya untuk metode

Bukti kausal PART 21 bertahan di bawah MSP dan max-logit, jadi peran populasi kalibrasi bukan artefak skor energi. Tetapi
penjelasan geometrisnya bukan "unknown di pusat sumber": unknown justru jauh dari μ_S, dan yang menentukan adalah posisi mean
referensi relatif terhadap μ_u. Estimator tanpa label terbaik (32 sampel energi terendah per batch) hanya menutup ≈ 1/6 jarak ke
oracle, tidak lolos uji konfirmatori pada data test, dan menjadi merugikan saat batch didominasi unknown, karena ia selalu
mengambil ekor energi terendah. Kenaikan di held-out int 1, PACE penuh, dan sebagian plug-in nyata tetapi tidak cukup untuk
menggantikan K2 full batch sebagai default: menurut aturan PREREG, estimator ini tidak boleh dijadikan metode. K2 full batch
tetap pilihan yang aman; estimator yang menargetkan mean unknown (bukan ekornya) dan tahan terhadap rasio tinggi masih terbuka.

## Lokasi

`PACE_FINAL/22_method/`: PREREG_PART22.md (+ A22-0, A22-sel), M1_selection.json, G1_*, N1_*, M1_*, S1_*, H1_*, T1_*, Q_STATUS.json,
F22_1_geometry, F22_2_headroom, RUNLOG.tsv, logs/. Kode: `pace_final/part22_method.py`, `pace_final/part22_chain.sh`.
Checkpoint per unit: `$VRDD_5080_ROOT/PART22/ckpt/` (lokal, tidak di-commit).
