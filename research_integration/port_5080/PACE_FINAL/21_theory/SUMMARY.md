# PART 21 v2: ringkasan (15 Des 2026)

Uji kausal mekanisme populasi kalibrasi, replay CPU pada logit PO_LR (F) yang sudah ada, DINOv2 off, IN-C (5 stream konfirmatori, Places365 deskriptif) dan
LAION-C int 3 (6 stream), seed 1-3. PREREG `a9b1f7a` (§2-§4 verbatim), amandemen A21-0, A21-1 (sebelum angka) dan A21-2 (bug C5, setelah angka) di
`PREREG_PART21.md`. Kode: `pace_final/part21_theory.py`; antrean `part21_chain.sh`; log `RUNLOG.tsv`, `logs/chain.txt`. Tidak ada GPU, tidak ada run baru,
tidak ada perubahan pada PACE, DOCO, TRIADE, atau hasil PART 20. Label hanya untuk evaluasi dan arm ORACLE (Δ, δ, komposisi w, P6/P7).

Angka: rata-rata unit stream × seed (rata-rata domain per unit). [CI95] = cluster bootstrap atas stream, B 10000, seed 0. Far IN-C hanya 3 klaster dan far LAION-C 4,
jadi CI cenderung terlalu sempit dan p terkecil 1e-4 (PREREG C.2). Near = uji tanda exact atas stream × domain setelah rata-rata seed (IN-C n = 30, LAION-C n = 12).

## Status tahap

| tahap | status | unit | waktu CPU | load sebelum → sesudah | commit |
|---|---|---|---|---|---|
| S0 inventaris + gate | COMPLETE | 36/36 | ≈ 14 menit (05:40-05:54, 1 proses) | 0,0 → 2,1 | `2bd5383` |
| C1 asumsi A1 | COMPLETE | 36/36 | 492 s | 0,0 → 1,9 | `cab47a5` |
| C2 intervensi arah (utama) | COMPLETE | 36/36 | 1563 s | 1,8 → 1,6 | `83311e8` |
| C3 komposisi | COMPLETE | 36/36 | 4869 s | 1,5 → 1,6 | `518807a` |
| C7 skala vs komposisi | COMPLETE | 36/36 | 13 s | 1,5 → 1,5 | `41c1fb0` |
| C4 prediktor | COMPLETE | 36/36 | 13 s | 1,4 → 1,4 | `4f5b94d` |
| C5 pasangan | COMPLETE setelah perbaikan bug (A21-2; run pertama salah, `50ea80d`) | 36/36 | ≈ 10 menit (09:48-09:58) | 0,3 → 1,7 | `726e229` |
| C6 korolari δ | COMPLETE | 36/36 | < 1 s | 1,5 → 1,5 | `c0d03d6` |
| C8 router per rasio | COMPLETE | 6 stream × 5 rasio, seed 1 | < 1 s | 1,4 → 1,4 | `e6cccd4` |
| C9 closed-set | COMPLETE (tidak BLOCKED) | 5 dataset × 3 seed | 100 s | 1,4 → 1,8 | `4dece1e` |

Tidak ada tahap FAILED/BLOCKED pada akhirnya. Insiden: (1) antrean menunggu 2 jam karena `nproc` di skrip mengikuti `OMP_NUM_THREADS` (diperbaiki `nproc --all`);
(2) S0 pertama keluar rc 1 hanya karena `print` JSON setelah semua gate ditulis PASS; (3) bug C5 (A21-2).

## Gate (S0, C3)

| gate | hasil | status |
|---|---|---|
| G-lin (A21-0) | residual relatif setelah lantai float16 dikeluarkan: maks 6,7e-6; mentah maks 1,014e-4 (225/378 domain > 1e-4 mentah, semua ≤ 1,1e-4); |ΔS| maks 1,3e-3; argmax sama ≥ 99,86% | PASS (dengan pelonggaran A21-0) |
| G-parity (AF full batch EMA 0,9 = K2 `01_main` M2) | |ΔH| maks 2,8e-14 (378 domain) | PASS |
| G-pop (P1, P2, P6, P7 = `population_ablation.csv`) | 4,3e-14 (rata-rata stream), 2,8e-14 (per domain) | PASS |
| G-C1 (CO EMA = E11 C1) | 2,8e-14 | PASS |
| G-math (Lemma 1, Proposisi 1a, beda hingga) | galat 7e-15, relatif 1,1e-10 | PASS |
| G-X1 (AF EMA n 24 = `X1_lambda_sweep_per_domain.csv`) | 5670 nilai, maks 4,3e-14 | PASS |

**Pelonggaran G-lin (A21-0), wajib disebut:** logit tersimpan float16, dan pembulatannya saja memberi residual relatif ≈ 1,00e-4. Ambang 1e-4 di prompt
tidak bisa dipenuhi secara mentah oleh format penyimpanan; 225 dari 378 domain di atas 1e-4 mentah. Linearitas sendiri terpenuhi (residual di luar
pembulatan ≤ 6,7e-6).

**Verifikasi independen** (hitung ulang langsung dari fitur dengan sklearn, tanpa mesin PART 21): C2 (base, −Δ, +Δ) dan C3 (CO/AF w 0 dan 1, AF P2 ukuran asli) pada
6 domain dari 3 unit: selisih ≤ 5e-8 (pembulatan CSV).

## Aturan keputusan §4

| ID | jenis | hasil | status | bukti |
|---|---|---|---|---|
| R1 IN-C | konfirmatori | D = +6,73 [+2,35, +8,94], 9/9, −Δ mengalahkan 100% arah acak; p Holm 0,0006 | **LOLOS** | `C2_rules.json`, `HOLM_R1_R3.json` |
| R1 LAION-C | konfirmatori | D = +11,33 [+7,64, +15,04], 12/12, 100%; p Holm 0,0006 | **LOLOS** | idem |
| R2 IN-C | konfirmatori | ΔAUROC(+Δ, a 1) = −13,19 [−22,01, −4,96], 0/9 | **LOLOS** | idem |
| R2 LAION-C | konfirmatori | −11,68 [−15,74, −7,61], 0/12 | **LOLOS** | idem |
| R3 IN-C (far, A21-1) | konfirmatori | CO AUROC(w 1) − AUROC(w 0) = +9,87 [+3,21, +15,23], 9/9; semua stream +14,70 [+7,98, +21,17] 15/15 | **LOLOS** | `C3_rules.json` |
| R3 LAION-C (far) | konfirmatori | +22,25 [+19,04, +25,75], 12/12; semua stream +21,05 [+18,68, +23,95] 18/18 | **LOLOS** | idem |
| R4 | deskriptif | IN-C: tanda P1 − P2 size-matched = ukuran asli di semua 6 sel (CO/AF × far/near/all; AUROC). LAION-C: CO sama tanda (keduanya **negatif**); AF far sama, AF near dan all **berbeda** tanda (size-matched −0,25 / −0,87, asli +0,17 / +0,03) | sebagian | `C3_rules.json` |
| R5 | eksploratif | korelasi parsial (ΔAUROC CO w1 − w0, ‖JWΔ‖² \| ‖Δ‖²), batch digabung: IN-C +0,27 [−0,04, +0,49], LAION-C +0,23 [−0,05, +0,33] | **GAGAL** (CI memuat 0) | `C4_predictors.csv` |
| R6 | deskriptif | near: D positif di 30/30 domain IN-C (p 2e-9) dan 12/12 LAION-C (p 5e-4); R3 near positif 30/30 dan 12/12 | dilaporkan, searah far | `C2_rules.json`, `C3_rules.json` |
| R7 | eksploratif | tanda −I cocok dengan G_raw − G_CO(0) dan AUROC_raw − AUROC_CO(0) di 100% domain (225 IN-C, 108 LAION-C) | **LOLOS**, tapi lihat catatan | `C6_rules.json` |
| R8 | eksploratif | far AUROC (AF − CO)(0,5) − (AF − CO)(0): IN-C +3,20 [+0,98, +4,76], LAION-C +5,76 [+5,43, +6,10]; − (AF − CO)(1): −1,29 / −3,98 | **GAGAL** (dan rata-rata tidak searah) | `C7_rules.json` |
| R9 | deskriptif | ACC(w1) − ACC(w0), CO semua stream: IN-C −0,11 [−0,18, −0,04], LAION-C −0,10 [−0,20, −0,00]; w* = 1 di setiap unit (15/15, 18/18), sedangkan π_u = 0,50 dan w_r = 0,29 (IN-C) / 0,46 (LAION-C) | dilaporkan | `C3_rules.json` |

Holm atas enam uji R1-R3: keenamnya p 1e-4, p Holm 6e-4, semua LOLOS.

## Hasil per cek

**C1 (A1).** Logit di μ_S hampir seragam: entropi ternormalisasi 0,9996, p_max 0,00124 (seragam 0,001). Median known 0,31 (IN-C) / 0,63 (LAION-C), unknown 0,49-0,79
/ 0,66-0,73. A1 terpenuhi di μ_S; fitur target sendiri jauh dari seragam.

**C2 (intervensi arah).** Pada basis CO w 0 (ORACLE known n 24), geser sepanjang −Δ naik monoton dengan a, +Δ turun monoton, 20 arah acak dengan ‖JWd‖ sama hampir datar
(IN-C far −0,51, LAION-C far −0,17 pada a 1). Sensitivitas sama arah dan besar: EMA (D +5,27 / +10,59), cross-fit (+6,91 / +11,62), pembanding arah acak dari data known
(+6,76 / +11,32). Biaya: ΔACC(−Δ, a 1) −0,18 [−0,21, −0,16] IN-C far, −0,15 LAION-C far. **Tak terduga:** −δ (menjauhi pusat sumber searah offset known) menurunkan AUROC
(IN-C far −9,40, LAION-C far −8,12) sambil menaikkan ACC sedikit (+0,15 / +0,16). Figur `F21_2_direction.pdf`.

**C3 (komposisi).** AUROC naik monoton dari w 0 ke w 1 untuk CO dan AF, near dan far; H juga monoton, jadi w* = 1 (referensi unknown murni) di setiap unit; ACC turun
sedikit (≤ 0,25 pp; sumbu ACC di `F21_3_tradeoff` sangat sempit, jangan dibaca sebagai efek besar). Size-matched: P1_24 ≈ oracle w 0,5 (mis. IN-C far CO AUROC 92,24 vs
92,23), jadi pada n tetap P1 hanya "campuran 50%". P1 − P2 ΔH: IN-C CO +0,47 [+0,16, +0,78] 15/15, AF +0,85 [+0,39, +1,39] 15/15; LAION-C CO +0,08 [−0,02, +0,18] 13/18, AF
+0,20 [+0,07, +0,34] 17/18. Pada n 24, LAION-C P1_24 − P2_24 ΔH ≈ 0 (CO −0,005, AF −0,005): keunggulan P1 di LAION-C datang dari ukuran, bukan komposisi. Basis
CO w 0 tanpa EMA (IN-C far AUROC 85,72) jauh di bawah F mentah (91,48): referensi known saja merusak deteksi.

**C7 (skala vs komposisi).** AF − CO tidak paling negatif di w 0,5; ia monoton naik dengan w: IN-C far AF − CO −4,35 [−6,39, −1,36] di w 0, +0,14 [−0,16, +0,66] di w 1;
LAION-C far −6,48 di w 0, +3,26 [+2,83, +3,90] di w 1. Near: AF − CO −8,37 (0/30) di w 0 dan +3,91 (30/30) di w 1 (IN-C). Jadi prediksi "suku w(1−w)Δ² membuat AF ≤ CO pada
campuran" dan "gain AF near ada di w 0 dan 1" **tidak didukung**: skala membantu bila referensi unknown, merugikan bila referensi known.

**C4 (Proposisi 1b).** Tanda ΔG_emp sama dengan prediktor (w/C)‖JWΔ‖² di 99-100% batch, tetapi besarnya meleset: median ΔG_emp/ΔG_pred ≈ 9 (IN-C) dan 12 (LAION-C) pada w 1,
jadi aproksimasi orde pertama meremehkan efek sekitar 10 kali. ‖JWΔ‖² dan ‖Δ‖² berkorelasi 0,95-0,97, sehingga korelasi parsial sulit dipisahkan; versi utama gagal (R5), versi
cross-fit dan dalam-unit positif dengan CI > 0 (sensitivitas, tidak mengubah status).

**C5 (pasangan P2 → P1, ukuran asli, tanpa EMA; setelah perbaikan A21-2).** Aproksimasi titik tengah akurat (galat relatif 0,05-1%), dan tanda nilai terealisasi
cocok dengan perubahan pasangan di 99,9% pasangan. IN-C: AUROC dalam batch naik +1,08 (CO) / +1,99 (AF) pp; pasangan dengan nilai teori (WΔ)ᵀ(p_u − p_k) positif (80% pasangan)
menyumbang +0,96 dari +1,08 (CO). Hampir seluruh kenaikan G datang dari pasangan yang **tidak** berganti urutan (CC/WW: 0,095 dari 0,098 untuk CO), sedangkan AUROC hanya
dari pasangan yang berpindah (WC 2,9% vs CW 1,8%): itulah sebabnya G dan AUROC bisa berbeda urutan. Tanda nilai teori (dengan Δ leave-one-batch-out) hanya cocok dengan arah
perubahan pasangan di 47-72% pasangan (IN-C far CO 72%, LAION-C ≈ 50%): Δ tingkat domain hampir tidak memprediksi pasangan mana yang bergerak. LAION-C: AUROC dalam batch
**turun** (CO −0,49, AF −0,24) walau G naik untuk CO, searah dengan C3 (P1 − P2 AUROC CO negatif di LAION-C).

**C6 (korolari δ).** I < 0 di 100% domain dan raw − CO(0) positif untuk G dan AUROC di 100% domain, jadi R7 lolos, tetapi **lemah**: tanda semua konstan, sehingga kecocokan 100%
tidak menguji banyak. Spearman (−I, ΔAUROC) per domain: LAION-C +0,72, IN-C −0,62 (semua stream, batch): besarnya tidak mengikuti I di IN-C.

**C8 (router per rasio, seed 1).** Presisi routing dari mask sama persis dengan yang tercatat (selisih 0,0 pp). π_u − w_r positif di semua stream × rasio. Gain P1 − P2 ΔH positif di
25/30 (6 stream); rata-rata 5 stream: r 0,10 +0,43, 0,25 +0,47, 0,50 +0,27, 0,75 +0,10, 0,90 −0,02, sedangkan π_u − w_r = 0,06, 0,14, 0,21, 0,17, 0,07. Spearman stream × rasio
+0,19 (H) / +0,25 (AUROC), antar rata-rata rasio −0,10. **Gain tidak sebanding dengan π_u − w_r**; tanda cocok 80-83%.

**C9 (closed-set).** Tanpa OOD, P1 − P2 (K2 EMA) ACC: IN-C +0,08 (rentang seed +0,07 s.d. +0,09), IN-L +0,11, IN-A +0,10, IN-R +0,55, IN-Sketch +0,26, walaupun false rejection router
44-58%. P1 tidak lebih buruk; selisih kecil dan positif.

## Temuan negatif

1. R5 gagal: ‖JWΔ‖² tidak terbukti memprediksi ΔAUROC di luar ‖Δ‖² (kolinear 0,95-0,97).
2. R8 gagal, dan prediksi skala §2 terbalik: AF lebih buruk dari CO bila referensi known, lebih baik bila referensi unknown; bukan paling buruk di campuran.
3. Proposisi 1b benar tanda, salah besar (≈ 10×).
4. C8: gain all-target tidak proporsional dengan π_u − w_r.
5. LAION-C: P1 − P2 pada ukuran sama ≈ 0 (CO dan AF); keunggulan P1 di sana dari ukuran populasi. R4 berbeda tanda untuk AF near/all.
6. Arah −Δ yang membantu deteksi menurunkan ACC sedikit (−0,15 s.d. −0,18 pp), dan w* = 1 menurunkan ACC −0,10 s.d. −0,11 pp: trade-off kecil tapi konsisten.
7. R7 lolos hanya karena semua tanda konstan.
8. −δ menurunkan AUROC besar (tak diprediksi).
9. C5: nilai teori Proposisi 1a pada tingkat pasangan hanya cocok ~50-72% dengan arah perubahan pasangan; di LAION-C P2 → P1 menurunkan AUROC dalam batch.

## Apa artinya untuk klaim mekanisme

Bagian kausal klaim didukung: pada logit yang sama, memindahkan fitur menjauh dari pusat unknown (−Δ) menaikkan AUROC dan arah sebaliknya menurunkannya, sedangkan arah
acak dengan pengaruh logit yang sama hampir tidak berbuat apa-apa; ini berlaku di kedua benchmark, far dan near, dengan dan tanpa EMA, dan dengan estimator cross-fit. Bersama
R3 (referensi unknown murni memberi AUROC tertinggi) dan C1 (pusat sumber memberi logit hampir seragam), ini konsisten dengan penjelasan "kalibrasi memetakan pusat populasi
referensi ke centroid sumber, sehingga unknown di referensi mendorong known menjauh dari titik seragam": unknown di populasi bukan kontaminasi. Bagian kuantitatif dan skala
tidak didukung: Proposisi 1b meremehkan besar efek sekitar 10 kali, ‖JWΔ‖² tidak terbukti sebagai prediktor khusus (R5), prediksi skala (R8, AF near) terbalik, dan gain
all-target per rasio tidak sebanding dengan kontaminasi router (C8). Arah −Δ dan Δ adalah arah beda rata-rata (ORACLE, label), jadi R1/R2 menunjukkan spesifisitas arah, bukan
bahwa PACE memakai Δ; dan referensi optimum untuk deteksi (unknown murni) bukan populasi yang dipakai PACE. Tidak ada klaim naskah ditulis di sini.
