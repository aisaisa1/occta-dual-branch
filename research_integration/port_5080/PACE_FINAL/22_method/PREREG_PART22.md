# PREREG PART 22 v1: dari mekanisme oracle ke estimator tanpa label (CPU, RTX 5080 host)

Ditulis 15 Des 2026, sebelum angka G1, N1, M1, S1, H1, T1 mana pun. Bagian A = salinan verbatim §2–§4 prompt PART 22 v1
(15 Des 2026). Bagian B = angka yang sudah pernah terlihat. Bagian C = tafsir yang dibekukan untuk hal yang tidak ditentukan
§2–§4. Setelah commit ini §4 tidak diubah; perubahan lain = amandemen `A22-x` bertanggal di akhir berkas, dengan daftar angka
yang sudah terlihat. Pemilihan estimator = amandemen `A22-sel` (aturan §1.7), di-commit sebelum angka test estimator mana pun.

# A. Salinan verbatim

## 2. Definisi (dibekukan)

- Fitur `x = (L − B) W⁺ᵀ` dari logit PO_LR (F), seperti PART 21. G-lin memakai definisi A21-0.
- Kalibrasi K2 affine dengan EMA ρ = 0,9 (default), kecuali disebut CO.
- **P1** full batch, **P2** routed-known (mask DOCO), **P7** ORACLE unknown, **P6** ORACLE known.
- **Headroom tertutup:** `HC = (X − P1) / (P7 − P1)` untuk AUROC dan H, dihitung per benchmark × kelompok setelah rata-rata unit.
- **Unit, CI, near/far:** sama dengan PART 21 (cluster bootstrap atas stream B = 10000 seed 0; near = uji tanda per domain).
  Far IN-C 3 klaster, LAION-C 4: laporkan menang/kalah sebagai bukti utama, CI sebagai pendamping.
- **Single:** satu K2 (referensi estimator) untuk klasifikasi dan deteksi.
- **Dual:** K2-cls dengan referensi P1 (full batch) untuk argmax; K2-det dengan referensi estimator untuk skor energi.
  Dua state EMA terpisah, fitur sama.

## 3. Stage

### G1. Geometri penyatu (deskriptif dengan ambang)
Per domain (label hanya untuk mengukur): `r_u = ‖μ_u − μ_S‖ / ‖δ‖`, `cos(JWΔ, −JWδ)`, entropi ternormalisasi dan p_max di μ_u
dan di μ_k, dan dekomposisi `Δ = −δ + (μ_u − μ_S)` (porsi norma tiap suku). Per near/far, per benchmark.
`G1_geometry.csv`, figur `F22_1_geometry.png/pdf`.

### N1. Alternatif norma logit
Ulang C2 (intervensi −Δ, +Δ, 20 acak dengan ‖JWd‖ sama, a ∈ {0,25; 0,5; 1}, basis CO w0, n = 24) dan R3 (CO w1 − w0) dengan skor
**MSP** dan **max-logit**, energi sebagai pembanding. Juga ukur perubahan rata-rata ‖ℓ‖ known dan unknown per arah.
`N1_scores.csv`, `N1_summary.csv`.

### M1. Estimator tanpa label (dev dulu)
Semua EMA ρ = 0,9; kalau populasi batch < `n_min` = 8, pakai state EMA sebelumnya (tidak update); catat frekuensinya.
- **E-rej:** referensi = sampel yang ditolak router DOCO (komplemen mask routed).
- **E-lam:** EMA terpisah routed (R) dan rejected (U); `m = λ m_R + (1−λ) m_U`, `s² = λ s_R² + (1−λ) s_U² + λ(1−λ)(m_R − m_U)²`;
  λ ∈ {0; 0,25; 0,5}.
- **E-topq (bebas router):** per batch, q% sampel dengan energi F mentah paling rendah (paling mirip unknown), q ∈ {25; 50}.
- Masing-masing dalam mode Single dan Dual.
Langkah:
1. Dev (IN-C Places365, seed 1): hitung semua varian, pilih **satu** konfigurasi dengan H tertinggi, dan **satu** varian
   bebas router terbaik (E-topq) untuk transfer ke plug-in. Tulis `A22-sel`, commit.
2. Test: jalankan semua varian pada IN-C (5 stream non-dev, seed 1–3) dan LAION-C int 3 (6 stream, seed 1–3).
   Laporkan ACC, AUROC, H, ΔH vs P1 dengan CI dan menang/kalah, HC, per near/far.
`M1_dev.csv`, `M1_test.csv`, `M1_summary.csv`, figur `F22_2_headroom.png/pdf`.

### S1. Keamanan
- Closed-set (data C9, 5 dataset × 3 seed): ACC terpilih − P1.
- Rasio unknown r ∈ {0,10; 0,25; 0,50; 0,75; 0,90}: seed 1, dan seed 2–3 kalau keluaran X6 lengkap (cek, jangan jalankan GPU).
  ΔH dan ΔACC vs P1 per rasio. Catat ukuran rata-rata populasi rejected/top-q per rasio.
`S1_closedset.csv`, `S1_ratio.csv`.

### H1. Held-out
Konfigurasi terpilih (beku) pada LAION-C int 1 (SM15 stage 2), seed 1–3, vs P1. `H1_heldout.csv`.

### T1. Transfer (deskriptif)
- PACE penuh: ganti K2-det PACE dengan estimator terpilih, fusi DINOv2 persis `tables_part2` (RunningZ, EMA 0,99). Vs PACE.
- Plug-in: varian E-topq terpilih pada logit K2 plug-in PART 10 (OSTTA, DOCO, EATA-UniEnt), dengan gate G-head/G-lin PART 10.
  Vs M+K2 (full batch).
`T1_transfer.csv`.

## 4. Aturan keputusan (dibekukan sebelum angka)

| ID | Aturan | Status |
|---|---|---|
| Q1 | Terpilih − P1: ΔH > 0 dengan CI bawah > 0, per benchmark (IN-C tanpa dev, LAION-C int 3) | Konfirmatori |
| Q2 | HC_AUROC far ≥ 0,30 di kedua benchmark | Konfirmatori (ambang) |
| Q3 | Closed-set rata-rata 5 dataset ΔACC ≥ −0,10; r 0,10 ΔH ≥ −0,10 (seed 1) | Konfirmatori (ambang, keamanan) |
| Q4 | Held-out LAION-C int 1: ΔH > 0 dengan CI bawah > 0 dan ≥ 12/18 unit menang | Konfirmatori |
| Q5 | N1: D_MSP far > 0 dengan CI bawah > 0, per benchmark | Konfirmatori |
| Q6 | G1: median r_u < 0,5 dan median cos > 0,7 di far, kedua benchmark | Deskriptif dengan ambang |
| Q7 | Dual − Single (konfigurasi sama): ΔACC dan ΔH dilaporkan | Deskriptif |
| Q8 | Transfer PACE penuh dan plug-in: tanda ΔH dan CI | Eksploratif |

Holm atas Q1 (2 uji), Q4, Q5 (2 uji). Kalau Q1 atau Q3 gagal, estimator itu tidak boleh dijadikan metode; laporkan sebagai
hasil negatif. Jangan memilih ulang hiperparameter di test.

# B. Yang sudah terlihat sebelum prereg ini

Aturan di bawah tidak buta terhadap data yang sama. Sudah terlihat pada logit PO_LR yang sama:

- **E4 P3 = E-rej Single dengan ambang fallback 2 (bukan n_min 8).** `04_population/population_ablation.csv`, rata-rata stream
  konfirmatori: IN-C P3 H 74,37 vs P1 74,38 (AUROC 85,67 vs 85,69), LAION-C P3 H 33,38 vs P1 33,36 (AUROC 63,75 vs 63,99);
  pangsa unknown populasi P3 0,69 (IN-C) dan 0,53 (LAION-C). Jadi E-rej Single sudah diketahui hampir nol terhadap P1.
  E-rej dengan n_min 8, E-lam, E-topq dan semua mode Dual belum pernah dihitung.
- P1, P2, P6, P7 (E4, PART 20 X1/X2, PART 21 S0/C3): P7 − P1 H konfirmatori +0,90 (IN-C) dan +0,60 (LAION-C); AUROC +2,37 dan
  +4,37. Ini penyebut HC; headroom H kecil, jadi HC_H sensitif terhadap derau.
- PART 21 lengkap (SUMMARY.md): R1–R3 lolos (energi, CO, momen per batch); w* = 1 di semua unit; ACC w1 − w0 −0,11 / −0,10;
  R5, R8 gagal. Energi pada intervensi −Δ sudah terlihat, MSP dan max-logit belum.
- PART 21 C1: entropi di μ_S 0,9996, median entropi per sampel known/unknown di bawah CO w0. Δ dan δ (norma rata-rata per domain)
  ada di `C2_intervention.csv`; r_u, cos(JWΔ, −JWδ), entropi di μ_u dan μ_k belum pernah dihitung.
- X6 (rasio unknown, seed 1–3): P1 (F+K2 all-target) vs P2 per rasio. Estimator belum pernah dihitung pada rasio mana pun.
- PART 10 plug-in (M vs M+K2) dan X7 (LAION-C int 1, P1/P2): angka P1 sudah terlihat; estimator belum.
- Persiapan PART 22: hanya struktur kode PART 21 dan berkas yang ada (tidak ada angka baru).

# C. Tafsir yang dibekukan

C.1 **Unit, kelompok.** Unit = stream × seed (rata-rata domain). IN-C test = textures, inaturalist, sun, ssb_hard, ninco (5 stream ×
3 seed = 15 unit); far IN-C = textures, inaturalist, sun (3 klaster). LAION-C int 3 dan int 1: 6 stream × 3 seed = 18 unit, far = 4
klaster. Places365 seed 1 = dev; Places365 seed 2–3 tidak termasuk test dan hanya dilaporkan deskriptif (dihitung sesudah `A22-sel`).
"all" = semua stream test benchmark itu. CI = `part20_k2x.boot` (cluster bootstrap atas stream, B 10000, seed 0), p dua sisi dari
bootstrap yang sama. Near = uji tanda eksak per stream × domain setelah rata-rata seed (sama dengan PART 21).

C.2 **K2 dan populasi referensi.** Affine seperti `part20_k2x.K2X` (EMA std + eps 1e-6, momen sumber default). P1, P2, P6, P7 memakai
aturan K2X asli (populasi < 2 → state tetap; batch pertama → seluruh batch), sehingga identik dengan PART 20/21 (gate G-ref).
Estimator memakai `n_min = 8`: populasi batch < 8 → state EMA tidak di-update; kalau state masih kosong, inisialisasi dari seluruh
batch (aturan K2X), dihitung sebagai fallback. Frekuensi fallback = fraksi batch yang tidak meng-update state.

C.3 **E-lam.** Dua state EMA terpisah: R (routed = mask `used` PO_LR) dan U (rejected = komplemen), masing-masing EMA mean dan EMA
std (std + eps, seperti K2X), masing-masing dengan n_min 8. `m = λm_R + (1−λ)m_U`, `s = sqrt(λs_R² + (1−λ)s_U² + λ(1−λ)(m_R − m_U)²)`
per dimensi. λ = 0 identik dengan E-rej (gate G-lam0, selisih 0); karena itu ruang pilihan dev = 5 populasi (E-rej, E-lam 0,25,
E-lam 0,5, E-topq 25, E-topq 50) × 2 mode = 10 konfigurasi; E-lam 0 dilaporkan sebagai salinan E-rej.

C.4 **E-topq.** Energi F mentah = `lse` logit PO_LR yang tersimpan (float64). Per batch 64: `round(64q/100)` sampel dengan energi
terendah (q 25 → 16, q 50 → 32), urutan `argsort` stabil. Tidak memakai mask router maupun label. Untuk plug-in (T1): energi logit
mentah metode itu (M).

C.5 **Single / Dual.** Single: logit = K2(referensi estimator); argmax dan energi dari logit itu. Dual: argmax dari K2(P1), energi dari
K2(estimator); dua state EMA terpisah. Untuk Dual, AUROC = AUROC Single dengan referensi yang sama (identitas, dicek).

C.6 **HC.** `HC_m = (mean X − mean P1) / (mean P7 − mean P1)` dengan mean = rata-rata unit pada kelompok itu. Untuk AUROC, P7 = K2(P7).
Untuk H, pembanding P7 berada pada mode yang sama dengan X: Single → P7 Single; Dual → P7 Dual (argmax K2(P1), energi K2(P7)).
Kalau |P7 − P1| < 0,05 pp di sel itu, HC dilaporkan "n/a (penyebut < 0,05)". Q2 memakai HC_AUROC far konfigurasi terpilih.

C.7 **Pemilihan dev.** Skor = rata-rata H 15 domain IN-C Places365 seed 1. Konfigurasi terpilih = argmax atas 10 konfigurasi C.3;
E-topq transfer = argmax atas 4 konfigurasi E-topq. Seri (selisih < 1e-9) → urutan daftar C.3, Single sebelum Dual. `A22-sel`
ditulis dengan angka dev semua konfigurasi dan di-commit sebelum angka test, closed-set, rasio, held-out, atau transfer estimator.
Pemilihan otomatis oleh kode (tidak ada penilaian manual).

C.8 **Q1.** ΔH terpilih − P1 pada kelompok "all" tiap benchmark (IN-C 5 stream, LAION-C int 3 6 stream). PASS = CI bawah > 0 dan
Holm menolak. Far/near dilaporkan sebagai pendamping (far: menang/kalah + CI; near: uji tanda).

C.9 **Q3.** Closed-set: data C9 (`part21_theory.closed_sets`), 5 dataset × 3 seed, momen EMA; ΔACC per dataset = rata-rata
(seed, domain); "rata-rata 5 dataset" = rata-rata sederhana 5 nilai dataset; ambang ≥ −0,10 pp. Mask router closed-set = `used`
dari run yang sama. Rasio: r 0,10, seed 1, 5 stream konfirmatori IN-C (Places365 dikecualikan seperti X6-R1), ΔH terpilih − P1 rata-rata
stream ≥ −0,10 pp; nilai 6 stream ditampilkan di sampingnya. Dua syarat harus lolos.

C.10 **Q4.** LAION-C int 1 (`part20_k2x.BENCH["laion_c_i1"]`), 6 stream × seed 1–3 = 18 unit, ΔH terpilih − P1 kelompok "all",
CI bawah > 0, Holm menolak, dan menang ≥ 12/18.

C.11 **Q5 (N1).** Sama dengan R1 PART 21: momen per batch (ρ 0), basis CO w0 (n 24, RNG X1), D = ΔAUROC(−Δ, a 1) − median 20 ΔAUROC
acak (a 1), RNG acak = stream `P21|C2|rand` PART 21 (urutan konsumsi sama, termasuk 20 permutasi data-random yang tidak dipakai),
far konfirmatori. MSP = max softmax(z + s); max-logit = max(z + s); AUROC known positif, tie ½. Gate G-N1: D energi = PART 21 C2
(selisih ≤ 1e-9). R3 MSP/max-logit = CO w1 − w0 momen per batch, gate energi = PART 21 C3. ‖ℓ‖ = norma L2 logit z + s per sampel;
dilaporkan perubahan rata-rata known dan unknown terhadap basis, per arah dan a.

C.12 **Q6 (G1).** Per domain dengan rata-rata domain penuh (bukan LOBO): μ_k, μ_u (label), δ = μ_k − μ_S, Δ = μ_u − μ_k.
r_u = ‖μ_u − μ_S‖/‖δ‖; cos(JWΔ, −JWδ); entropi ternormalisasi dan p_max dari softmax(Wμ + b) di μ_u, μ_k, μ_S; dekomposisi: porsi
proyeksi `(−δ)·Δ/‖Δ‖²` dan `(μ_u − μ_S)·Δ/‖Δ‖²` (jumlah 1), dan rasio norma ‖δ‖/‖Δ‖, ‖μ_u − μ_S‖/‖Δ‖, di ruang fitur dan ruang JW.
Median atas baris domain × seed kelompok far konfirmatori. Q6 lolos kalau kedua median memenuhi ambang di kedua benchmark.

C.13 **Holm.** 5 uji: Q1 IN-C, Q1 LAION-C, Q4, Q5 IN-C, Q5 LAION-C, `part20_k2x.holm` α 0,05. Q2, Q3, Q6 = ambang, tanpa Holm.

C.14 **S1 rasio.** Data X6 (`part20_x6.bench`): seed 1 untuk semua r; seed 2–3 dipakai kalau 15/15 domain ada untuk setiap stream
(dicek dari berkas, tidak ada GPU). r 0,50 = data utama. Ukuran populasi: rata-rata |rejected| dan |top-q| per batch, plus pangsa
unknown populasi (evaluasi saja).

C.15 **T1.** PACE penuh = `part20_x0` M5: K2 affine all-target → `part20_k2x.Fuse` (kelas = rata-rata log-softmax ViT dan DINOv2;
skor = RunningZ(lse ViT) + RunningZ(lse DINOv2)); state Fuse per stream. Estimator terpilih Single: K2(estimator) menggantikan K2
untuk kelas dan skor; Dual: kelas dari K2(P1), skor dari K2(estimator). Gate G-PACE: P1 = 01_main M5 per domain (≤ 1e-6).
Benchmark: IN-C 5 stream test, LAION-C int 3, LAION-C int 1 (kalau DINOv2 int 1 ada). Plug-in: varian E-topq terpilih (q dan mode
dari `A22-sel`), momen sumber A0-matched PART 10, skor energi, metode valid PART 10 (`DECISION.json` valid = OSTTA, EATA-UniEnt, DOCO),
tier B1 (IN-C s1), B2 (LAION-C s1), B3 (IN-C s2, s3). Gate G-plug: M+K2 replay = `k2_plugin_per_domain.csv` (energi) ≤ 1e-6;
G-head/G-lin = `validity_checks`/`DECISION.json` PART 10 (tidak dihitung ulang dari GPU). Mode Dual plug-in: kelas dari M+K2.

C.16 **Gate stage.** G-ref: P1, P2, P6, P7 mesin PART 22 = PART 21 `S0_gates_per_domain.csv` (ACC, AUROC, H ≤ 1e-9) di setiap unit
M1/H1 yang dihitung PART 21; G-P3: E-rej dengan ambang 2 = E4 P3 posthoc pada unit dev (≤ 1e-6); G-lam0; G-dual (AUROC Dual = Single).
Gate gagal = HARD FAIL untuk stage itu.

C.17 **Komputasi.** Satu proses, CPU, nice 19, 2 thread, cek beban `nproc --all`. Checkpoint per unit di
`$VRDD_5080_ROOT/PART22/ckpt/<stage>/`. Kode baru `pace_final/part22_method.py`; `part21_theory.py` dan berkas hash-pin hanya di-import.

# D. Amandemen

**A22-0 (15 Des 2026, 12:20 WIB; sesudah G1, N1, M1 dev).** Pembanding gate G-ref (C.16) dan G-N1 (C.11) adalah baris checkpoint
PART 21 (`$VRDD_5080_ROOT/PART21/ckpt/{s0,c2,c3}`), yaitu sumber tak-dibulatkan dari CSV PART 21. CSV-nya dibulatkan ke 9 digit
signifikan, sehingga ambang 1e-9 tidak bisa diuji terhadap CSV. Hasil: G-ref selisih 0 (15 domain dev), G-N1 selisih 0 (378 domain),
G-P3 1,4e-14, G-lam0 0. G-ref untuk LAION-C int 1 (tidak dihitung PART 21) = `23_laion_i1_population/X7_per_domain.csv` (≤ 1e-6).
Panel 3 figur F22_1 diganti dari porsi proyeksi (selalu berjumlah 1, jadi garis lurus) ke rasio norma kedua suku. Ini hanya
tampilan; angka tidak berubah. Angka yang sudah terlihat: G1 (Q6 gagal: median r_u far 2,97 IN-C dan 1,10 LAION-C; median cos 0,67
dan 0,80), N1 (D_MSP far +3,88 IN-C dan +4,56 LAION-C, CI bawah > 0), dan M1 dev (tabel di bawah).

**A22-sel (15 Des 2026, 12:20 WIB; sesudah M1 dev, sebelum angka test estimator mana pun).** Pemilihan otomatis oleh kode
(C.7), unit dev IN-C Places365 seed 1, 15 domain, H rata-rata domain (`M1_selection.json`, `M1_dev.csv`):

| konfigurasi | H dev | ΔH vs P1 |
|---|---|---|
| **top50\|S (E-topq 50, Single) = TERPILIH** | 73,674 | +0,440 |
| top50\|D | 73,638 | +0,403 |
| top25\|D | 73,542 | +0,307 |
| top25\|S | 73,535 | +0,301 |
| rej\|S | 73,500 | +0,265 |
| rej\|D | 73,465 | +0,231 |
| lam0.25\|S | 73,391 | +0,157 |
| lam0.25\|D | 73,373 | +0,139 |
| lam0.5\|D | 73,218 | −0,016 |
| lam0.5\|S | 73,211 | −0,023 |

P1 dev 73,234; P7 Single dev 74,483 (+1,249). Konfigurasi terpilih (beku untuk Q1–Q4, H1, T1 PACE) = **top50|S**: per batch 32
sampel dengan energi F mentah terendah, satu K2 (EMA 0,9) untuk kelas dan skor. Varian E-topq untuk transfer plug-in = **top50|S**
(sama). Tidak ada pemilihan ulang di test.
