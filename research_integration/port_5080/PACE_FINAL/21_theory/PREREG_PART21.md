# PREREG PART 21 v2: uji kausal mekanisme populasi kalibrasi (CPU, RTX 5080 host)

Ditulis 14 Des 2026, sebelum angka C1–C9 mana pun. Bagian A = salinan verbatim §2–§4 prompt PART 21 v2 (14 Des 2026, 21:15 WIB).
Bagian B = angka yang sudah pernah terlihat. Bagian C = tafsir yang dibekukan untuk hal yang tidak ditentukan §2–§4.
Setelah commit ini §4 tidak diubah; perubahan lain = amandemen `A21-x` bertanggal di akhir berkas, dengan daftar angka yang sudah terlihat.

# A. Salinan verbatim

## 2. Teori (dibekukan)

Fitur rekonstruksi `x = (L − B) W⁺ᵀ` dari logit PO_LR (F), DINOv2 off. `μ_S`, `σ_S` = momen sumber K2 default (source300).
`W`, `b` head ViT, `C` kelas, `J = I − 11ᵀ/C`, `p(x̃) = softmax(W x̃ + b)`, `S = lse(W x̃ + b)`.
Per domain (bukan per batch, lihat §3 estimator): `μ_k`, `μ_u` mean fitur true-known dan true-unknown, `Δ = μ_u − μ_k`,
`δ = μ_k − μ_S`. Referensi dengan fraksi unknown `w`: `m(w) = (1−w)μ_k + wμ_u` (secara empiris: sampel referensi berukuran
tetap dengan komposisi w).
- **CO (centering-only):** `x̃ = x − m(w) + μ_S`.
- **AF (affine):** μ dan σ dari populasi referensi yang sama, seperti K2.
- `G` = mean S known − mean S unknown.

Lemma 1 (eksak): `m(w) = μ_k + wΔ`; per dimensi `s²(w) = (1−w)σ_k² + wσ_u² + w(1−w)Δ²`.
Proposisi 1a (eksak, CO): `dG/dw = E_u[(WΔ)ᵀp_u(w)] − E_k[(WΔ)ᵀp_k(w)]`; pair-level `d(S_k − S_u)/dw = (WΔ)ᵀ(p_u − p_k)`.
Proposisi 1b (aproksimasi, butuh A1 "logit di μ_S hampir seragam"): `G(w) ≈ G(0) + (w/C)‖JWΔ‖²`.
Korolari δ (A1): `G_raw − G_CO(w=0) ≈ −(1/C)(JWΔ)·(JWδ)`.
Prediksi kausal: menggeser fitur sepanjang −Δ menaikkan AUROC; arah acak dengan **‖JWd‖ yang sama** tidak; +Δ menurunkan.
Prediksi skala: suku `w(1−w)Δ²` menyusutkan arah pemisah, sehingga AF ≤ CO di far-OOD untuk referensi campuran; gain AF di
near-OOD berasal dari koreksi varians, bukan komposisi.

## 3. Cek

**Data:** IN-C (5 stream konfirmatori + Places365 deskriptif) dan LAION-C int 3 (6 stream), seed 1–3, F, DINOv2 off.
**Unit:** benchmark × stream × seed. **CI:** cluster bootstrap atas stream, B = 10000, seed 0. **Near-OOD** (`ssb_hard`,
`ninco`) hanya 2 stream: untuk near, pakai uji tanda per domain (exact binomial) dan label deskriptif; jangan bootstrap atas
stream. **Momen:** per batch tanpa EMA untuk analisis utama; EMA ρ = 0,9 sensitivitas (dilabeli).
**Estimator Δ dan δ:** leave-one-batch-out per domain (Δ untuk batch t dihitung dari batch lain di domain yang sama), supaya
tidak ada noise kuadrat dan tidak sirkular. Sensitivitas: cross-fit dua belahan acak dalam batch (inner product antar-belahan).
**Ukuran referensi:** tetap n = 24 (k known, 24 − k unknown, sampling seperti X1 PART 20, RNG tercatat). Fallback seperti X1,
catat `fallback_rate`.

### S0. Inventaris dan gate
- Inventaris logit, label, batch_idx, mask routing DOCO (IN-C, LAION int 3, seed 1–3; E5A seed 1 semua rasio; run closed-set
  bila ada). `S0_INVENTORY.json`.
- G-lin: `W x + b` mereproduksi logit, residual relatif ≤ 1e-4.
- G-parity: AF full batch, EMA 0,9 mereproduksi K2 default `01_main` per domain (|ΔH| ≤ 1e-6).
- G-pop: AF dengan populasi P1, P2, P6, P7 mereproduksi `04_population/population_ablation.csv` (≤ 1e-6).
- Gagal gate = HARD FAIL untuk cek yang bergantung.

### C1. Asumsi A1 (deskriptif)
Entropi ternormalisasi dan max prob di `μ_S`; bandingkan dengan median pada known target **dan** unknown target per benchmark.
`C1_centroid.csv`.

### C2. Intervensi arah (UJI UTAMA, kausal)
- Basis: CO dengan referensi w = 0 (ORACLE known, n = 24).
- Tambahkan translasi `x̃ ← x̃ + a·d̂`, `a ∈ {0,25; 0,5; 1}` dalam satuan ‖Δ‖, untuk arah:
  `d = −Δ`, `d = +Δ`, `d = −δ`, dan 20 arah acak Gaussian yang diskalakan supaya **‖JWd‖ = ‖JWΔ‖**.
- Ukur ΔAUROC, ΔACC, ΔH terhadap basis, per near/far.
- Statistik utama: `D = ΔAUROC(−Δ, a=1) − median_20 ΔAUROC(acak, a=1)`.
- `C2_intervention.csv`, `C2_summary.csv`, figur `F21_2_direction.png/pdf`.

### C3. Kurva komposisi dan trade-off (CO dan AF)
- `w ∈ {0; 0,25; 0,5; 0,75; 1}` ORACLE n = 24, plus P2 (routed, mask DOCO, subsample ke n = 24 dan juga ukuran asli) dan P1
  (full batch, subsample ke n = 24 dan juga ukuran asli). Subsample size-matched memisahkan efek komposisi dari ukuran.
- Per w: ACC, AUROC, H, G, dan dua suku Proposisi 1a (`E_u[(WΔ)ᵀp_u]`, `E_k[(WΔ)ᵀp_k]`) dihitung terpisah.
- `w*` = argmax H pada grid; bandingkan dengan π_u dan w_r.
- `C3_composition.csv`, figur `F21_3_tradeoff.png/pdf` (ACC, AUROC, H vs w; panel near/far; CO dan AF).

### C4. Prediktor dan uji rasio (Proposisi 1b)
- Per batch: `ΔG_emp(w) = G_CO(w) − G_CO(0)`; prediktor `(w/C)‖JWΔ‖²` dan prediktor nol `‖Δ‖²`, `‖WΔ‖²`.
- Laporkan: korelasi parsial (ΔG_emp, ‖JWΔ‖² | ‖Δ‖²), median rasio ΔG_emp/ΔG_pred, dan hal yang sama untuk ΔAUROC.
- `C4_predictors.csv`.

### C5. Pair-level (deskriptif, penjelasan temuan 3)
- Untuk P2 → P1 (CO dan AF): sampel ≤ 2000 pasangan (k, u) per batch, hitung transisi WC/CW/CC/WW dan nilai
  `(WΔ)ᵀ(p_u − p_k)` di titik tengah. Laporkan fraksi perubahan AUROC yang berasal dari pasangan dengan nilai positif vs negatif,
  dan kenapa G dan AUROC berbeda urutan (pasangan mana yang menggerakkan G tapi tidak flip).
- `C5_pairs.csv`.

### C6. Korolari δ (eksploratif)
- Per domain: `I = (JWΔ)·(JWδ)`. Bandingkan tanda `−I` dengan `G_raw − G_CO(0)` dan `AUROC_raw − AUROC_CO(0)`.
- `C6_delta.csv`.

### C7. Skala vs komposisi
- AF − CO per w, per near/far: ΔAUROC, varians S known dan unknown.
- Uji prediksi: di far-OOD, AF − CO lebih negatif saat w(1−w) besar; di near-OOD, gain AF tetap ada pada w = 0 dan w = 1
  (referensi murni, tanpa suku campuran).
- `C7_scale.csv`.

### C8. Kontaminasi router per rasio (konfirmasi, seed 1)
- `w_r` per r ∈ {0,10; 0,25; 0,50; 0,75; 0,90}; bandingkan dengan presisi routing yang sudah tercatat (17% di r 0,90).
- Prediksi gain P1 − P2 ∝ (π_u − w_r); Spearman tanda dengan gain teramati. `C8_router.csv`.

### C9. Closed-set (sanity)
- Kalau ada logit run tanpa OOD: P1 vs P2 harus hampir sama pada ACC (selisih hanya dari false rejection). Kalau tidak ada,
  BLOCKED, jangan menjalankan GPU.

## 4. Aturan keputusan (dibekukan)

| ID | Aturan | Status |
|---|---|---|
| R1 | Far-OOD: D > 0 dengan CI bawah > 0, per benchmark | Konfirmatori (IN-C, LAION terpisah) |
| R2 | Far-OOD: ΔAUROC(+Δ, a=1) < 0 dengan CI atas < 0, per benchmark | Konfirmatori (IN-C, LAION terpisah) |
| R3 | CO: AUROC(w=1) − AUROC(w=0) > 0 dengan CI bawah > 0 pada referensi n = 24, per benchmark | Konfirmatori (IN-C, LAION terpisah) |
| R4 | P1 − P2 size-matched (n = 24) bertanda sama dengan P1 − P2 ukuran asli | Deskriptif |
| R5 | Korelasi parsial ‖JWΔ‖² dengan ΔAUROC CO (kontrol ‖Δ‖²) > 0 | Eksploratif |
| R6 | Near-OOD: arah D dan R3 dilaporkan dengan uji tanda per domain | Deskriptif |
| R7 | Tanda −I cocok dengan arah raw vs CO(0) di ≥ 80% domain | Eksploratif |
| R8 | Far-OOD: AF − CO di w = 0,5 < AF − CO di w ∈ {0, 1} | Eksploratif |
| R9 | ACC(w=1) − ACC(w=0) dan w* dilaporkan dengan CI | Deskriptif |

Holm atas R1–R3 (enam uji). Kalau R1 gagal (arah acak setara dengan −Δ), laporkan bahwa efek tidak spesifik arah; itu hasil
penting, jangan diulang dengan setting lain.

# B. Yang sudah terlihat sebelum prereg ini

Aturan di bawah tidak buta terhadap data yang sama. Sudah terlihat pada logit PO_LR yang sama:

- PART 20 X1 (n = 24, EMA 0,9): kurva AUROC/ACC/H terhadap komposisi untuk V-aff, V-mu, V-sd; referensi unknown-only memberi AUROC
  tertinggi. Karena itu **R3 bukan prediksi buta**: versi EMA dan affine-nya sudah diketahui positif. Yang baru: CO, tanpa EMA.
- E4 (P0–P7), E11 (C1 = centering-only, C2–C5), X2, X3, X4 (energi known/unknown), X7, X8, E5A dan X6 seed 1 (rasio unknown).
- Persiapan PART 21: hanya bentuk data (64 per batch, 156 batch per domain; known per batch 22–41) dan residual G-lin pada 6 domain (C.1).

Belum pernah dihitung: Δ, δ, ‖JWΔ‖, intervensi arah (C2), suku Proposisi 1a, prediktor C4, nilai pair-level C5, I (C6), AF − CO per w, w_r per rasio
dari mask (hanya presisi routing yang sudah tercatat).

# C. Tafsir yang dibekukan

**C.1 Gate G-lin (A21-0, ditetapkan sebelum angka C1–C9).** Logit tersimpan sebagai float16. Pembulatannya saja memberi residual relatif
±1,00e-4, persis di ambang. Pada 6 domain yang dicek: residual 0,995e-4 sampai 1,011e-4; lantai pembulatan teoretis (q²/12 per entri, diproyeksikan
ke komplemen ruang kolom W) 0,996e-4 sampai 1,010e-4. Ambang 1e-4 mentah jadi akan gagal/lolos karena format penyimpanan, bukan karena
linearitas. Definisi gate: `sqrt(max(‖R‖² − lantai², 0)) / ‖L‖ ≤ 1e-4` per domain, dan `‖R‖/‖L‖ ≤ 1,1e-4`. Hasil ambang mentah (jumlah domain
> 1e-4) tetap dilaporkan. Ini pelonggaran terhadap bunyi prompt dan ditulis demikian di SUMMARY.

**C.2 Rata-rata dan CI.** Metrik dihitung per domain (semua sampel domain), lalu rata-rata domain per unit (stream × seed). Far IN-C = textures,
inaturalist, sun (3 klaster; Places365 terpisah, deskriptif). Far LAION = places365, textures, inaturalist, sun (4 klaster). CI = `part20_k2x.boot`.
Dengan 3–4 klaster bootstrap cenderung terlalu sempit dan p terkecil = 1/B; jumlah menang per stream ikut dilaporkan. Status PASS R1–R3 = syarat CI di §4
terpenuhi **dan** ditolak Holm (α 0,05, enam uji, p dua sisi dari bootstrap). Near: uji tanda dua sisi atas stream × domain setelah rata-rata 3 seed
(IN-C n = 30, LAION n = 12), karena seed memakai gambar yang sama; hitungan per seed ikut ditulis.

**C.3 Momen.** Utama: momen batch itu sendiri. Populasi < 2 sampel: momen seluruh batch, dihitung sebagai fallback. Sensitivitas EMA: aturan `K2X` (ρ 0,9, state
kontinu antar-domain, populasi < 2 → EMA tidak berubah). σ = std populasi + 1e-6.

**C.4 Referensi n = 24.** Fungsi `part20_x1.population` dan tag RNG X1 (`n24|k{24,18,12,6,0}`), sehingga AF + EMA harus mereproduksi
`X1_lambda_sweep_per_domain.csv` V-aff (gate tambahan G-X1), dan CO + EMA full batch harus mereproduksi E11 C1 (gate tambahan G-C1). P1 n = 24: 24 sampel
acak dari batch. P2 n = 24: 24 sampel acak dari yang dirutekan; kalau < 24, dipakai semua dan dihitung. Referensi adalah bagian dari batch yang dinilai (seperti K2).

**C.5 Δ dan δ.** Batch t memakai rata-rata semua sampel known/unknown dari batch lain di domain yang sama (berbobot sampel). Cross-fit: batch dibelah acak dua
(strata known/unknown); intervensi untuk satu belahan memakai Δ dari belahan lain; kuadrat norma = inner product antar-belahan (bisa negatif).

**C.6 C2.** Referensi known n = 24 yang sama untuk basis dan semua arm. `−Δ`, `+Δ`: panjang a‖Δ_t‖. `−δ`: arah −δ_t dengan panjang a‖Δ_t‖; baris tambahan
`−δ (matched)` disamakan di ‖JWd‖ (deskriptif). Acak: 20 arah Gaussian isotropik di ruang fitur, **tetap per unit × domain**, skala per batch sehingga
‖JWd‖ = ‖JWΔ_t‖ (arah baru per batch akan menambah derau offset antar-batch dan menguntungkan −Δ). Median_20 diambil per domain, lalu rata-rata domain. Deskriptif: fraksi
arah acak yang dikalahkan −Δ, dan D dengan median setelah rata-rata domain. Sensitivitas D: EMA; cross-fit (a = 1).

Batasan yang diketahui di muka: (i) menggeser kedua kelas dengan vektor yang sama hanya mengubah AUROC lewat non-linearitas softmax; −Δ adalah arah beda rata-rata, jadi R1/R2
menguji spesifisitas arah, bukan bahwa Δ arah terbaik; (ii) arah acak isotropik hampir tegak lurus dengan ragam data, jadi pembanding ini
lemah dibanding arah kovarians data; baris tambahan deskriptif `acak-data`: 20 arah beda antara dua subset acak berukuran sama dari sampel **known** domain itu (arah ragam
alami tanpa identitas unknown), diskalakan ‖JWd‖ yang sama. Tidak ikut aturan mana pun; (iii) C2 memakai label (ORACLE).

**C.7 C3.** Arm ORACLE w ∈ {0; 0,25; 0,5; 0,75; 1}, P1_24, P2_24, P1 dan P2 ukuran asli; CO dan AF; tanpa EMA (utama) dan EMA. Komposisi nyata setelah pengisian
kekurangan (`unknown_share`) dilaporkan. Suku Proposisi 1a hanya untuk CO, dengan Δ_t leave-one-batch-out. G memakai S per domain. π_u = fraksi unknown batch; w_r = fraksi unknown di
mask routing. w* = argmax H per unit (seri → w terkecil). R4: tanda rata-rata ΔAUROC P1 − P2 per benchmark × grup × {CO, AF}, plus fraksi unit yang tandanya sama.

**C.8 C4/R5.** Baris = batch. ΔG dan ΔAUROC dihitung di dalam batch. R5: korelasi parsial Pearson (ΔAUROC CO(w=1) − CO(w=0), ‖JWΔ‖² | ‖Δ‖²), semua batch stream
konfirmatori (near + far) digabung per benchmark; CI bootstrap klaster stream; PASS = CI bawah > 0 di kedua benchmark. Δ leave-one-batch-out hampir konstan dalam satu domain, jadi ini terutama korelasi
antar-domain. Sensitivitas: korelasi dalam unit (pusat per unit), agregat per domain, dan prediktor cross-fit. Rasio ΔG_emp/ΔG_pred: median per w.

**C.9 C5.** P1 dan P2 ukuran asli tanpa EMA. Semua pasangan bila ≤ 2000 per batch, selain itu 2000 acak. Titik tengah = rata-rata logit kedua keadaan. Nilai = `(WΔ)ᵀ(p_u − p_k)`; tambahan
nilai terealisasi dengan pergeseran logit sebenarnya. Pasangan hanya di dalam batch, jadi AUROC-nya AUROC dalam batch.

**C.10 C6/R7.** Satu domain = stream × seed × domain, semua stream konfirmatori. I = rata-rata batch dari (JWΔ_t)·(JWδ_t). PASS bila kecocokan tanda ≥ 80% untuk G **dan** AUROC di kedua benchmark; keduanya
dilaporkan terpisah. CO(0) tanpa EMA; raw = logit asli.

**C.11 C7/R8.** R8 PASS per benchmark bila CI atas [(AF − CO)(0,5) − (AF − CO)(w)] < 0 untuk w = 0 **dan** w = 1 (AUROC, far). Prediksi near (gain AF > 0 di w = 0 dan 1) = uji tanda.

**C.12 C8.** Seed 1, 6 stream (Places365 ikut karena deskriptif; nilai 5 stream juga ditulis). w_r dari mask `used` PO_LR. Gain = `F+K2 all-target − F+K2 routed-known` (AUROC, H, ACC) dari
`05_unknown_ratio/e5a_per_domain.csv`. Spearman atas stream × rasio dan korelasi dalam stream; fraksi tanda cocok.

**C.13 C9.** Logit closed-set yang sudah ada: IN-C (3 seed), IN-L, dan IN-A/R/Sketch (protokol R3). K2 default (EMA 0,9) dan tanpa EMA; P1 vs P2; ACC, dan laju false rejection (1 − laju routing).

**C.14 R9** memakai CO (utama) dan AF, stream konfirmatori, serta per near/far (near tanpa bootstrap).

**C.15 Uji matematika** (bukan angka C): Lemma 1 dan Proposisi 1a dicek dengan beda hingga pada data sintetis (`--selftest`) dan dalam S0 pada satu domain nyata (galat saja yang dilaporkan).

# D. Amandemen

(A21-0: lihat C.1.)

**A21-1 (14 Des 2026, sebelum angka C1-C9 mana pun).** §4 R3 tidak menyebut grup. Karena R6 menaruh R3 near di uji tanda dan §3 melarang bootstrap stream untuk near,
R3 (masuk Holm) dihitung pada **far-OOD**, sama seperti R1-R2. Nilai semua stream konfirmatori ditulis di sebelahnya, dan bila kesimpulannya berbeda hal itu ditulis di SUMMARY.
Angka yang sudah terlihat: hanya yang tercantum di bagian B.

**A21-2 (15 Des 2026, setelah angka C1–C9 terlihat).** Bug kode di C5: `lse`/`logsm` (final_system) mereduksi sumbu 1, tetapi C5 memanggilnya pada array
3-D (batch × 64 × kelas), sehingga skor dihitung atas sampel, bukan kelas. Tanda: galat titik tengah 5–12 kali (harus ≪ 1) dan kecocokan tanda 0,50. Perbaikan: reshape ke 2-D;
definisi C5 tidak berubah. Angka C5 yang salah sudah terlihat (`C5_pairs.csv` commit `50ea80d`); C5 deskriptif, tidak ada aturan §4 yang memakainya. Tahap lain memakai array 2-D
(diverifikasi independen untuk C2 dan C3).
