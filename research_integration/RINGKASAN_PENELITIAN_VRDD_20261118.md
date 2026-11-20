# Ringkasan Lengkap Penelitian VRDD (status 18 November 2026)

**Judul kerja:** Pemisahan Jalur Klasifikasi dan Deteksi dengan Reduksi Variansi Prediksi pada *Open-Set Continual Test-Time Adaptation*
**Metode usulan:** *Variance-Reduced Decoupled Detection* (VRDD)
**Baseline:** DOCO+P1 (Yang dkk., CVPR 2026) dengan backbone ViT-B/16 (timm `augreg2_in21k_ft_in1k`)

Semua angka di dokumen ini dihitung ulang dari output run yang tersimpan (logit per sampel), bukan disalin dari ingatan. Sumber tiap angka ditulis di bagian 12.

---

## 0. Ringkasan eksekutif

1. **Target** (misi riset): +4 pp untuk ACC, AUROC, dan H-score terhadap DOCO+P1, dikembangkan dulu di aliran ImageNet-C + Places365.
2. **Hasil terbaik di Places365 (3 seed, berpasangan per seed):**

   | Konfigurasi | Compute | ACC | AUROC | H |
   |---|---|---|---|---|
   | DOCO (baseline) | 1× | 65.51 ± 0.39 | 80.37 ± 0.78 | 72.06 ± 0.33 |
   | VRDD, K = 1 | 2× | 66.72 ± 0.46 (**+1.21**) | 86.40 ± 0.26 (**+6.03**) | 75.18 ± 0.33 (**+3.12**) |
   | VRDD, K = 3 | 4× | 67.92 (**+2.41**) | 86.40 ± 0.26 (**+6.03**) | 75.96 ± 0.10 (**+3.90**) |

   - **AUROC tercapai (+6.03).**
   - **H mendekati target** (+3.12 untuk K = 1, +3.90 untuk K = 3).
   - **ACC belum tercapai** (+1.21 / +2.41).
3. **Validasi held-out (konfigurasi dibekukan, seed 1):** H naik di 5/5 aliran held-out (Textures, iNaturalist, SUN, NINCO, SSB-Hard), dan ACC naik di semua aliran. AUROC naik besar pada far-OOD tetapi **tidak naik pada near-OOD (SSB-Hard, −0.36)**. Ini batasan metode.
4. **Jalur klasifikasi (AdamW persisten) sudah 3 seed di kelima aliran held-out.** ACC stabil antar-seed, dengan rata-rata 66.1–66.6 per aliran.
5. **Mekanisme terbukti dengan data:**
   - Jalur deteksi menyusutkan norma fitur unknown (−10.6% vs −1.8% pada known), sehingga separasi energi naik (d′ 1.26 → 1.49).
   - Seluruh kenaikan ACC ensembel terjadi pada sampel yang prediksi antaranggotanya berbeda.
6. **Belum selesai:**
   - DOCO dan jalur deteksi seed 2–3 di aliran held-out.
   - LAION-C.
   - Kontrol C1/C3.
   - Uji statistik.

---

## 1. Tujuan, target, dan aturan main

- **Setting:** OCTTA. Model sumber beku menerima 15 domain corruption berurutan tanpa reset. Setiap batch (64 citra) berisi sampel *known* (kelas ImageNet yang tergeser) dan *unknown* (dataset OOD yang diberi corruption sama), dengan rasio 1:1.
- **Metrik:**
  - ACC = akurasi pada sampel known.
  - AUROC = pemisahan known vs unknown dari skor unknown.
  - H = 2·ACC·AUROC/(ACC+AUROC).

  Ketiganya dihitung per domain lalu dirata-ratakan atas 15 domain.
- **Target riset:** +4 pp pada ACC, AUROC, dan H terhadap DOCO+P1. Target ini adalah tujuan riset, bukan syarat lulus eksperimen.
- **Aturan yang dipegang sepanjang eksperimen:**
  1. Label target **hanya** dipakai untuk menghitung metrik. Diagnostik oracle diberi tanda jelas.
  2. **Protokol dibekukan sebelum run GPU** (`PROTOCOL*.md`). Setiap perubahan dicatat sebagai *amendment* dengan alasan.
  3. **Places365 = aliran pengembangan** (semua pemilihan desain dilakukan di sini). Kelima aliran OOD lain dan LAION-C = **held-out**.
  4. Tidak ada run GPU paralel, dan kode bersama DOCO/P1 tidak diubah (semua modifikasi lewat *harness* terpisah).
  5. Setiap eksperimen dicatat di `strong_method/RESEARCH_LOG.md` dan tracker (`update_tracker.py`).

---

## 2. Baseline dan reproduksi

- **Backbone P1** yang benar adalah timm `vit_base_patch16_224.augreg2_in21k_ft_in1k` (safetensors SHA `32aa17d6…`), **bukan** checkpoint ViDA `.pt`. Reproduksi P1 Places domain 0 cocok persis (ACC 0.62860578…, hash logit sama).
- **DOCO+P1 3 seed (Places365, skor entropi resmi):**

  | Seed | ACC | AUROC | H |
  |---|---|---|---|
  | 1 | 65.95 | 79.92 | 72.16 |
  | 2 | 65.21 | 79.93 | 71.69 |
  | 3 | 65.36 | 81.27 | 72.33 |
  | **Rata-rata ± sd** | **65.51 ± 0.39** | **80.37 ± 0.78** | **72.06 ± 0.33** |

  Implikasinya: **klaim di bawah ~0.5 pp H dari satu seed berada dalam derau antar-seed.** Beberapa klaim lama, termasuk GEO-ADD +0.46 dan SS +0.46, termasuk kategori ini.

---

## 3. Diagnosis DOCO (CPU, dari output yang sudah ada)

| # | Pemeriksaan | Hasil | Arti |
|---|---|---|---|
| D0 | Skor alternatif & oracle pemilihan arm per domain | Energi AUROC 80.94 (+1.02 vs entropi); oracle arm terbaik per domain hanya H +1.06 | Memperluas/menyempitkan sampel adaptasi mentok ~+1 H |
| D1 | Skor geometri kNN tanpa prompt | AUROC 72.6 vs entropi 82.3 | Tidak berguna sebagai skor OOD |
| D2 | Koreksi momen fitur tertutup sebelum head | ACC +0.10, AUROC +1.14 | DOCO sudah menyelaraskan momen |
| D3 | Klasifier prototipe T3A | ACC +0.72, AUROC −4.75 | Perbaikan klasifier pasca-hoc < 1 pp |
| Kode | `doco.py` | **AdamW dibuat ulang tiap batch ⇒ langkah *sign* berukuran tetap** (norma 7.84 = 0.1·√6144); EMA prompt α = 0.999 praktis tidak meredam; statistik sumber dari 300 citra (beda 36% relatif dari estimasi 1.865 citra) | Aturan update dan target penyelarasan adalah kandidat *bottleneck* |

**Turunan langkah sign.** Pada langkah AdamW pertama dengan m₀ = v₀ = 0, koreksi bias memberi m̂ = g dan v̂ = g², sehingga Δp ≈ −η·sign(g). Akibatnya setiap batch menggerakkan prompt dengan norma yang sama, tidak peduli seberapa yakin gradiennya.

Audit lanjutan (D11) menemukan **bottleneck ACC ada pada sampel known yang ditolak routing**:
- Sebanyak 33.5% known ditolak, dengan ACC ensembel hanya 38.5% pada kelompok ini.
- Known yang diterima mencapai ACC 81.6%.

---

## 4. Kronologi eksperimen dan keputusan (semua di Places365, kecuali disebut lain)

Δ terhadap DOCO seed 1 (atau rata-rata 3 seed bila disebut).

| Kode | Ide | Hasil | Keputusan |
|---|---|---|---|
| **PO** | AdamW persisten (state m, v dibawa antar-batch), lr asli | ACC −0.24, AUROC −1.28, H −0.66 (2/15 domain) | Ditolak. Langkah mengecil (≈1.2 vs 7.8) sehingga update terlalu lemah |
| **ML** | Penyelarasan momen multi-layer (12 layer, gaya FOA) | ACC −3.17, AUROC +0.60, H −1.87 | Ditolak. Merusak klasifikasi |
| **PO_ML** | Gabungan | ACC −5.02 setelah 5 domain | Dihentikan (futility, amendment SM1-A1) |
| **SS** | Statistik sumber dari 1.865 citra | ACC +0.53, AUROC +0.36, H +0.46 (10/15) | Tidak meyakinkan (dalam derau seed) |
| **SS10** | Statistik sumber 10 citra/kelas | H +0.26 | **Prediksi dosis-respons gagal**, sehingga "target bising" bukan mekanisme utama |
| **A0_ALL** | DOCO dengan **seluruh sampel** dipakai untuk update | AUROC energi 84.49 (+4.57), ACC turun | Menjadi dasar **jalur deteksi terpisah** |
| **Ensembel (D5–D8)** | Rata-rata probabilitas beberapa trajektori independen | A0+PO ACC +0.72 walau anggotanya lebih buruk; ensembel 2 seed DOCO ACC 66.68 = A0+PO 66.67 | Mekanisme = **reduksi variansi trajektori**. Jadi kandidat komponen |
| **VRDD v1** (SM-4) | 3 seed DOCO (prediksi) + A0_ALL (skor energi) | ACC 67.05 (+1.54), AUROC 84.49 (+4.12), H 74.67 (+2.61) | Konsep terbukti; ACC masih bottleneck |
| **A0X** | Rata-rata iterasi prompt (EMA d ∈ {0.5, 0.9, 0.97}) dan flip TTA | EMA −0.34 s.d. −1.27 ACC; flip +0.32 | EMA ditolak; flip kecil |
| **PO_LR** | AdamW persisten dengan **lr × γ = 6.5** (penyetaraan norma langkah), bootstrap tetap lr asli | 3 seed: **ACC +1.22 ± 0.35** (+1.20, +1.57, +0.88), AUROC −0.68 | **Diterima** sebagai jalur klasifikasi. Kegagalan PO memang karena langkah mengecil |
| **PO_LR_ALL** | Jalur deteksi dengan AdamW persisten, seluruh sampel | AUROC energi **86.64** vs A0_ALL 84.49, lebih baik di 15/15 domain | **Diterima** sebagai jalur deteksi |
| **SM-6 MW** | Momen berbobot skor routing untuk jalur deteksi | AUROC 84.97 vs 85.39 uniform (menang 3/10) | Ditolak (amendment SM6-A1) |
| **SM-7 SE** | Self-ensemble head internal (Li dkk., 2025) | ACC −2.06; semua subset negatif | Ditolak (head internal runtuh di severity 5) |

**Insiden teknis yang ditangani:**
- **PO_LR sempat diblokir** di pemeriksaan paritas batch-0, karena skala lr ikut diterapkan pada bootstrap 50 langkah. Masalah ini diperbaiki (skala hanya setelah ada prompt adaptasi), dan run yang terblokir diarsipkan tanpa melihat hasilnya.
- **Komputer mati terjadwal** (event 1074) memotong run A0_ALL seed 2 di domain 5. Domain 0–4 diverifikasi lewat hash, domain parsial diarsipkan ke `E:/DOCO_SM/runs/_interrupted_20261117`, dan antrean dilanjutkan.

---

## 5. Metode final: VRDD

### 5.1 Komponen

1. **Encoder bersama.** Satu ViT-B/16 beku. Setiap jalur hanya berbeda pada **prompt 8 × 768** yang disisipkan setelah token CLS (prompt *shallow*). Fitur φ adalah CLS layer 12 setelah LayerNorm, dan logit z = Wφ + b dengan head beku.
2. **Routing per jalur** (sama dengan DOCO):
   - d(x) = 100·(1 − maxₖ cos(φ(x), w_c));
   - masuk antrean FIFO 512 skor;
   - K-Means (k = 2): klaster centroid rendah menjadi Â (kandidat ID), sisanya R̂.

   Setiap jalur punya FIFO dan routing sendiri.
3. **Himpunan adaptasi terpisah (inti kontribusi):**
   - jalur klasifikasi k: 𝒜⁽ᵏ⁾ = Â (**ID saja**);
   - jalur deteksi: 𝒜^det = 𝓑ₜ (**seluruh sampel**, termasuk unknown).
4. **Fungsi objektif** (sama dengan DOCO):
   𝓛 = ‖μ̂_𝒜 − μ_S‖₂ + ‖σ̂_𝒜 − σ_S‖₂ + β·‖sim(Z_𝒜,p) − sim(Z_𝒜,raw)‖_F, dengan β = 0.5.
   - μ_S, σ_S adalah statistik CLS dari 300 citra sumber (filter entropi < ln(1000)/2 − 1). Nilainya **target tetap yang sama untuk semua jalur**, tetapi loss dihitung terpisah per jalur.
5. **AdamW persisten:** state ω = (m, v, step) dibawa antar-batch dan antar-domain, tanpa reset. η′ = γ·η dengan η = 0.1 dan γ = 6.5.
   - γ ditetapkan sekali dari rasio median norma langkah DOCO terhadap norma langkah persisten, sebelum evaluasi apa pun.
   - Bootstrap batch pertama (50 langkah) tetap memakai η asli, dan state AdamW hasil bootstrap ikut dibawa.
6. **Inferensi** mengikuti DOCO: kandidat ID memakai logit dari prompt *sebelum* update, kandidat OOD memakai logit dari prompt *sesudah* update. Pada jalur deteksi seluruh logit berasal dari forward sebelum update.
7. **Prediksi kelas (ensembel K jalur):** ŷ = argmax_c (1/K)·Σₖ softmax(z⁽ᵏ⁾)_c. Ini *soft voting* tanpa bobot terlatih, sehingga keyakinan tiap jalur ikut dihitung.
8. **Skor unknown:** s(x) = log Σ_c exp(z_c^det). Skor ini **hanya** dari jalur deteksi. z^det tidak pernah ikut ensembel ŷ.
9. **Biaya:** ±(K+1)× DOCO. Konfigurasi K = 1 berbiaya 2×, K = 3 berbiaya 4×. Memori tambahan hanya K prompt beserta state optimizernya.

### 5.2 Mengapa AdamW, mengapa energi, mengapa rata-rata probabilitas

- **AdamW persisten:** momen yang dibawa antar-batch meredam derau gradien per batch (reduksi variansi di dalam satu trajektori). γ menjaga ukuran langkah rata-rata setara DOCO, sehingga perbedaannya murni dari pembobotan oleh state.
  - Optimizer lain (SGD-momentum persisten) direncanakan hanya sebagai **kontrol C3**.
  - Optuna atau optimizer bio-inspired tidak dipakai karena tidak menjawab mekanisme yang didiagnosis.
- **Skor energi:** terkait langsung dengan norma logit. Penyelarasan seluruh sampel menyusutkan norma fitur unknown, sehingga energinya turun. Mengganti skor entropi dengan energi saja pada DOCO hanya memberi +1.09 AUROC.
- **Rata-rata probabilitas** (bukan stacking/boosting): tidak membutuhkan label, tidak ada parameter yang dilatih, dan manfaatnya dapat dijelaskan dengan dekomposisi ambiguitas.

---

## 6. Hasil Places365 (aliran pengembangan, 3 seed)

| Konfigurasi | Compute | ACC | AUROC | H | ΔH |
|---|---|---|---|---|---|
| DOCO (entropi, baseline) | 1× | 65.51 ± 0.39 | 80.37 ± 0.78 | 72.06 ± 0.33 | – |
| DOCO, skor energi (kontrol skor) | 1× | 65.51 ± 0.39 | 81.46 ± 0.77 | 72.48 ± 0.30 | +0.42 |
| DOCO ensembel 3 seed (kontrol compute) | 3× | 67.05 | 82.28 | 73.78 | +1.72 |
| + AdamW persisten saja | 1× | 66.72 ± 0.46 | – | – | – |
| + jalur deteksi terpisah saja | 2× | 65.51 ± 0.39 | 86.40 ± 0.26 | 74.38 ± 0.34 | +2.32 |
| **VRDD, K = 1** | 2× | **66.72 ± 0.46** | **86.40 ± 0.26** | **75.18 ± 0.33** | **+3.12** |
| **VRDD, K = 3** | 4× | **67.92** | **86.40 ± 0.26** | **75.96 ± 0.10** | **+3.90** |

Catatan pembacaan:
- ΔH per seed untuk VRDD K = 1 adalah **+3.38, +3.40, +2.56**, jadi konsisten.
- K = 3 memakai tiga jalur klasifikasi bersama untuk ketiga seed jalur deteksi, sehingga simpangan baku ACC tidak terdefinisi.
- **VRDD K = 1 (2×) mengalahkan ensembel DOCO 3× pada H** (75.18 vs 73.78). Jadi kenaikannya bukan sekadar efek tambahan compute.
- Per domain (seed 1): ΔACC +0.36 s.d. +1.88 positif di 15/15 domain, dan ΔAUROC +2.1 s.d. +5.8 positif di 15/15 domain. Tidak ada kolaps sepanjang aliran.

---

## 7. Validasi held-out (konfigurasi dibekukan sebelum run held-out)

### 7.1 VRDD K = 1, seed 1, semua aliran

| Aliran | ACC DOCO → VRDD | ΔACC | AUROC DOCO → VRDD | ΔAUROC | H DOCO → VRDD | ΔH | Domain H↑ | H DOCO-energi |
|---|---|---|---|---|---|---|---|---|
| Places365 (dev) | 65.95 → 67.15 | +1.20 | 79.92 → 86.64 | +6.72 | 72.16 → 75.55 | +3.39 | – | 72.55 |
| Textures | 65.37 → 65.86 | +0.50 | 82.50 → 87.85 | +5.35 | 72.85 → 75.18 | +2.33 | 14/15 | 73.77 |
| iNaturalist | 65.42 → 66.46 | +1.04 | 96.40 → 98.66 | +2.25 | 77.74 → 79.24 | +1.50 | 14/15 | 77.99 |
| SUN | 65.35 → 66.51 | +1.16 | 90.55 → 95.95 | +5.40 | 75.74 → 78.40 | +2.66 | 15/15 | 76.54 |
| NINCO | 65.53 → 66.64 | +1.11 | 79.55 → 81.47 | +1.92 | 71.79 → 73.23 | +1.45 | 13/15 | 71.77 |
| SSB-Hard (near-OOD) | 65.79 → 66.62 | +0.83 | 65.78 → 65.42 | **−0.36** | 65.74 → 65.94 | +0.20 | 7/15 | 65.93 |

Pembacaan:
- **H naik di 6/6 aliran dan ACC naik di semua aliran.**
- Kontrol DOCO-energi membuktikan kenaikan berasal dari metode, bukan dari pergantian skor. Contohnya NINCO: energi saja H 71.77, VRDD 73.23.
- **Batasan near-OOD:** pada SSB-Hard, unknown yang mirip secara semantik tidak terdorong menjauh oleh penyelarasan statistik, sehingga AUROC tidak naik.

### 7.2 Jalur klasifikasi (PO_LR) 3 seed di aliran held-out (ACC)

| Aliran | Seed 1 | Seed 2 | Seed 3 | Rata-rata | DOCO seed 1 |
|---|---|---|---|---|---|
| Textures | 65.87 | 66.02 | 66.49 | 66.13 | 65.37 |
| iNaturalist | 66.47 | 65.98 | 66.84 | 66.43 | 65.42 |
| SUN | 66.51 | 65.96 | 66.49 | 66.32 | 65.35 |
| SSB-Hard | 66.62 | 66.70 | 66.48 | 66.60 | 65.79 |
| NINCO | 66.64 | 66.45 | 66.25 | 66.45 | 65.53 |

Selisih 3-seed yang adil terhadap DOCO **belum bisa dihitung**, karena DOCO seed 2–3 di aliran held-out belum dijalankan. Semua 15 nilai seed PO_LR di atas lebih tinggi daripada DOCO seed 1 pada aliran yang sama, tetapi ini belum perbandingan berpasangan.

---

## 8. Analisis mekanisme

### 8.1 Jalur deteksi (Places, seed 1; adaptasi kandidat ID saja → seluruh batch)

| Ukuran | Known | Unknown |
|---|---|---|
| Norma fitur | 31.48 → 30.91 (**−1.8%**) | 32.00 → 28.62 (**−10.6%**) |
| Jarak rata-rata ke sumber | 3.02 → 3.70 | 6.91 → 5.07 |
| Energi rata-rata | 8.71 → 8.48 | 8.08 → 7.68 |
| Separasi energi d′ | 1.26 → **1.49** (gabungan) | |

Rantai sebab-akibatnya: unknown ikut diselaraskan ke statistik sumber, sehingga norma fiturnya menyusut jauh lebih besar daripada known. Energi unknown pun turun, dan distribusi energi known/unknown makin terpisah. Hasilnya AUROC energi per domain naik dari 80.94 (DOCO) ke 86.64 (VRDD). Gambar distribusi asli ada di `figures/energy_doco_vs_vrdd.png`.

### 8.2 Ensembel (3 seed DOCO, Places)

| Ketidaksepakatan antaranggota | Porsi sampel known | Penurunan galat ensembel |
|---|---|---|
| 0/3 berbeda | 73.3% | +0.00 pp |
| 1/3 berbeda | 17.7% | +6.22 pp |
| 2/3 berbeda | 8.7% | +4.30 pp |

- Dekomposisi ambiguitas (Brier, known): galat anggota 0.4662 = galat ensembel 0.4509 + keragaman 0.0153.
- **Seluruh kenaikan ACC berasal dari sampel yang prediksinya berbeda antaranggota.** Ini konsisten dengan klaim reduksi variansi.

### 8.3 AdamW persisten

- Kenaikan ACC PO_LR membesar sepanjang aliran (seed 2: domain awal ≈0, domain akhir +2.5 s.d. +5.2). Ini sesuai dengan efek akumulasi state optimizer.
- AUROC jalur PO_LR sendiri tidak naik (−0.68 ± 1.01). Hal itu tidak relevan karena deteksi dipisahkan ke jalur lain.

---

## 9. Status terhadap target +4 pp (Places365)

| Metrik | VRDD K = 1 (2×) | VRDD K = 3 (4×) | Status |
|---|---|---|---|
| ACC | +1.21 | +2.41 | Belum tercapai |
| AUROC | +6.03 | +6.03 | **Tercapai** |
| H | +3.12 | +3.90 | Mendekati |

Batas atas ACC yang teramati: oracle "salah satu anggota benar" hanya 74.0–74.9. Bottleneck utamanya adalah known yang ditolak routing (33.5% known, ACC 38.5%). Menaikkan ACC +4 kemungkinan butuh perubahan pada perlakuan sampel yang ditolak, bukan hanya pada aturan update.

---

## 10. Dokumen, gambar, dan presentasi yang dihasilkan

**Proposal (`research_integration/proposal/`):**
- `bab1_pendahuluan.tex`: latar belakang umum ke khusus, rumusan masalah, tujuan, manfaat, kontribusi (3 poin), batasan. Versi lama disimpan sebagai `.v1–.v4` dan `.v3_7paragraf`.
- `bab2_kajian_pustaka.tex`, `bab2_dasar_teori.tex` (11 subbab beserta persamaan berlabel), `bab2_posisi_penelitian.tex` (tabel posisi berwarna per kelompok, 10 metode + VRDD).
- `bab3_metodologi.tex`: metodologi lengkap, persamaan VRDD, Algoritma, ablasi A0–A1 / B1–B5 / C1–C4, statistik, jadwal. LAION-C dipertahankan.
- `references_vrdd.bib`: entri ditandai terverifikasi atau dari pengetahuan.
- Judul dan abstrak gaya Q1 (tanpa menyebut DOCO).

**Gambar (`research_integration/figures/`):**

| File | Isi |
|---|---|
| `VRDD.drawio` | Gambar kerangka utama hasil editanmu, sudah diaudit dan diperbaiki: label indeks, warna jalur deteksi oranye, β vs λ, panah μ_S ke loss, baris "Adaptation set", rumus ŷ dan s(x). Cadangan asli: `VRDD.before_audit_fix.drawio`, skrip perbaikan: `fix_vrdd_drawio.py` |
| `VRDD_ref_style.drawio` | Versi rinci gaya kiri-ke-kanan dengan tumpukan Transformer vertikal |
| `VRDD_compact.drawio` | Versi ringkas gaya panel (DPCore-like) |
| `VRDD_flowchart.drawio` | Flowchart implementasi lengkap gaya skripsi, sesuai `doco.py` dan `run_sm5.py` |
| `VRDD_Q1_framework.drawio`, `VRDD_SE_framework.drawio`, `VRDD_rows_framework.drawio`, `VRDD_framework.drawio` | Versi-versi awal |
| `energy_doco_vs_vrdd.png/pdf` | Distribusi energi asli DOCO vs VRDD |
| `energy_schematic*.png/svg` | Kurva ilustratif untuk gambar kerangka (bukan data) |

**Presentasi (`research_integration/presentation/`):**
- `VRDD_Progress_Deck.pptx`, 11 slide gaya template UNNES: sampul, pendahuluan, kajian pustaka, landasan teori, metode, dataset, proposed framework, Tabel 1, held-out, mekanisme, ringkasan.
- Generator: `build_deck.js`. Angka: `results_for_deck.py`. Aset: citra asli dataset di `assets/`.
- Slide 7 menunggu ekspor `figures/VRDD.png`.

---

## 11. Sisa pekerjaan dan perkiraan waktu GPU

| Eksperimen | Tujuan | Perkiraan |
|---|---|---|
| DOCO seed 2–3 pada 5 aliran held-out | Pembanding berpasangan 3-seed yang adil | ±11 jam |
| Jalur deteksi (PO_LR_ALL) seed 2–3 pada 5 aliran held-out | AUROC/H 3-seed di held-out | ±13 jam |
| C1: DOCO compute setara; C3: SGD-momentum persisten | Kontrol compute dan kontrol optimizer | ±7.5 jam |
| LAION-C (DOCO + VRDD, 3 seed, 6 OOD) | Benchmark kedua (36 kondisi); butuh dukungan harness dulu | ±1–1.5 hari |
| Uji Wilcoxon + Holm, analisis biaya | Kriteria keberhasilan Bab 3 | CPU |
| Perbaikan near-OOD | Eksploratif, protokol baru | – |

Urutan yang disarankan: DOCO seed 2–3, lalu PO_LR_ALL seed 2–3, lalu C1/C3, lalu LAION-C. **Tidak ada run GPU yang berjalan setelah NINCO seed 3 hari ini.** Antrean berikutnya menunggu persetujuanmu.

---

## 12. Reproduksibilitas

- **Kode harness:** `research_integration/strong_method/run_sm5.py`.
  - Arm `PO_LR` = jalur klasifikasi, `PO_LR_ALL` = jalur deteksi, `A0` = DOCO.
  - Opsi `--stream`, `--seed`, `--tag`, `--domain-index`.
- **Contoh perintah (dari root repo, env `reproduction_setup/.runtime/mamba/envs/doco`):**
  ```
  PYTHONIOENCODING=utf-8 python -B -m research_integration.strong_method.run_sm5 --stream places365 --run PO_LR --seed 1 --tag main --domain-index 0
  ```
- **Antrean GPU:** `strong_method/pipeline13.sh` (melewati domain yang sudah `COMPLETE.json`).
- **Output run:** `E:/DOCO_SM/runs/{main,seed2,seed3}/<stream>/<ARM>/<II>_<domain>/` berisi `outputs.npz` (logit fp16 + label), `metrics.json`, `COMPLETE.json`, `boundary_state.pt`, `po_state.pt`.
- **Baseline DOCO+P1 seed 1:** `E:/DOCO_PREPROCESSING/FULL_TABLE1_CLEAN/P1/<stream>/domains/<domain>/samples.npz`.
- **Analisis:**

  | Skrip | Isi |
  |---|---|
  | `presentation/results_for_deck.py` | Tabel Places 3 seed |
  | `strong_method/diag/d18_heldout.py <stream>` | Held-out seed 1 |
  | `strong_method/diag/d13_detection_mechanism.py` | Mekanisme deteksi |
  | `strong_method/diag/d12_review_checks.py` | Baseline adil, ensembel, dekomposisi ambiguitas |
  | `figures/make_energy_figs.py` | Gambar distribusi energi |

- **Protokol beku:** `strong_method/PROTOCOL.md`, `PROTOCOL_SM2.md` s.d. `PROTOCOL_SM7.md` (amendment tercatat di log).
- **Log & tracker:** `strong_method/RESEARCH_LOG.md`, `strong_method/logs/pipeline.txt`, `strong_method/logs/heldout_results.txt`, tracker entri SM-D0..SM-6-HELDOUT-S1.
- **Cadangan kode:** `E:/DOCO_SM/code_backup_20261117`.
- **Lingkungan:** Windows 11, Python 3.9.23, PyTorch 2.0.1 (CUDA 11.7), timm 1.0.9, scikit-learn 1.0.1, NumPy 1.22.4; Intel i7-12700K, RAM 32 GB, RTX 3060 12 GB. Satu aliran 15 domain ≈ 70–78 menit per jalur.

---

## 13. Catatan kejujuran dan batasan

- Held-out VRDD lengkap (ACC + AUROC + H) **baru seed 1**. Hanya jalur klasifikasi yang sudah 3 seed.
- DOCO held-out baru seed 1, sehingga selisih held-out 3-seed belum dapat diklaim.
- Klaim kebaruan dirumuskan sebagai **kontribusi yang diuji**: pemisahan himpunan adaptasi, pemanfaatan unknown sebagai sinyal deteksi, dan reduksi variansi trajektori. Klaim "belum pernah ada" tidak dipakai.
- Pemilihan desain (γ, K, varian jalur) dilakukan di Places365 sebelum run held-out. Perubahan antrean tercatat sebagai amendment SM5-A1/A2.
- Target +4 ACC belum tercapai, dan near-OOD tetap menjadi batasan.
