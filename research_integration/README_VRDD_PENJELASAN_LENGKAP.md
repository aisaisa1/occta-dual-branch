# README — Memahami VRDD dari Nol sampai Hasil Eksperimen

> Untuk siapa: kamu yang harus **paham betul** lalu **menjelaskan ke profesor**.
> Cara baca: berurutan. Setiap bagian memakai bagian sebelumnya. Kotak "Contoh angka" berisi angka mainan supaya rumusnya terasa. Angka hasil eksperimen yang asli ditandai **[ASLI]**.
>
> Status: 18 November 2026. Dokumen pendamping yang lebih ringkas: `RINGKASAN_PENELITIAN_VRDD_20261118.md`.

---

## Daftar isi

1. [Cerita singkat dalam 6 kalimat](#1-cerita-singkat-dalam-6-kalimat)
2. [Masalahnya: model "kaget" dan "bertemu orang asing"](#2-masalahnya-model-kaget-dan-bertemu-orang-asing)
3. [Bahan dasar: gambar, angka, vektor](#3-bahan-dasar-gambar-angka-vektor)
4. [Vision Transformer (ViT-B/16) langkah demi langkah](#4-vision-transformer-vit-b16-langkah-demi-langkah)
5. [Token CLS: dari mana, ke mana, untuk apa](#5-token-cls-dari-mana-ke-mana-untuk-apa)
6. [Dari CLS ke jawaban: logit, softmax, prediksi](#6-dari-cls-ke-jawaban-logit-softmax-prediksi)
7. [Visual prompt: satu-satunya bagian yang boleh berubah](#7-visual-prompt-satu-satunya-bagian-yang-boleh-berubah)
8. [Loss, gradien, dan backpropagation (tanpa takut)](#8-loss-gradien-dan-backpropagation-tanpa-takut)
9. [Optimizer: SGD, Adam, AdamW, dan "langkah sign"](#9-optimizer-sgd-adam-adamw-dan-langkah-sign)
10. [DOCO (metode pembanding) secara lengkap](#10-doco-metode-pembanding-secara-lengkap)
11. [Cara menilai: ACC, AUROC, H-score](#11-cara-menilai-acc-auroc-h-score)
12. [Diagnosis: apa yang salah dengan DOCO](#12-diagnosis-apa-yang-salah-dengan-doco)
13. [VRDD: metode kita, komponen per komponen](#13-vrdd-metode-kita-komponen-per-komponen)
14. [Satu batch VRDD dari awal sampai akhir](#14-satu-batch-vrdd-dari-awal-sampai-akhir)
15. [Data dan skenario uji](#15-data-dan-skenario-uji)
16. [Perjalanan eksperimen: yang gagal dan yang berhasil](#16-perjalanan-eksperimen-yang-gagal-dan-yang-berhasil)
17. [Hasil akhir dan cara membacanya](#17-hasil-akhir-dan-cara-membacanya)
18. [Mengapa metode ini bekerja (bukti mekanisme)](#18-mengapa-metode-ini-bekerja-bukti-mekanisme)
19. [Batasan yang harus diakui](#19-batasan-yang-harus-diakui)
20. [Latihan menjawab pertanyaan profesor](#20-latihan-menjawab-pertanyaan-profesor)
21. [Kamus istilah](#21-kamus-istilah)
22. [Lampiran: di mana file dan angka berada](#22-lampiran-di-mana-file-dan-angka-berada)

---

## 1. Cerita singkat dalam 6 kalimat

1. Kita punya model pengenal gambar (ViT) yang sudah pintar mengenali **1.000 jenis benda** dari ImageNet.
2. Di dunia nyata gambar yang datang bisa **rusak** (berkabut, berderau, buram), dan rusaknya **berganti-ganti terus**, sehingga model jadi sering salah.
3. Selain itu, kadang datang gambar **benda yang tidak pernah dipelajari** (misalnya pemandangan, tekstur), dan model harus bilang "ini bukan kelas yang saya kenal".
4. Metode terbaik sebelumnya (**DOCO**) menyesuaikan model sedikit demi sedikit tanpa kunci jawaban, tapi memakai **satu jalur** untuk dua pekerjaan yang kebutuhannya bertentangan, dan langkah penyesuaiannya **goyang** (bervariansi tinggi).
5. Metode kita (**VRDD**) **memisahkan** jalur "menebak kelas" dan jalur "mendeteksi orang asing", lalu **meredam goyangan** dengan optimizer yang punya ingatan dan dengan merata-ratakan beberapa jalur.
6. Hasilnya di data pengembangan: **AUROC +6.03, H-score +3.12 s.d. +3.90, ACC +1.21 s.d. +2.41** dibanding DOCO, dan kenaikan ini **bertahan** di 5 dataset uji lain, kecuali deteksi pada data yang sangat mirip (near-OOD).

---

## 2. Masalahnya: model "kaget" dan "bertemu orang asing"

### 2.1 Pergeseran domain (*domain shift*)

Model belajar dari foto-foto bersih (**domain sumber**). Saat dipakai, fotonya bisa berkabut, bersalju, berderau, buram, atau terkompresi JPEG (**domain target**). Distribusi gambarnya **bergeser**, dan akurasi turun.

Contoh nyata di data kita: foto anak anjing yang sama dalam versi *clean*, *gaussian noise*, *motion blur*, *fog*, dan *snow*. Manusia masih mengenalinya, tetapi model banyak salah.

### 2.2 Test-Time Adaptation (TTA)

Idenya: **saat ujian berlangsung** (*test time*), model menyesuaikan diri sedikit **tanpa kunci jawaban** (tanpa label). Yang tersedia hanya gambar-gambar yang datang.

### 2.3 Continual: domain berganti terus tanpa reset

Gambar datang berurutan dalam **15 domain** (15 jenis kerusakan, misalnya noise → blur → … → JPEG). Model **tidak di-reset** di antara domain, jadi kesalahan bisa menumpuk.

### 2.4 Open-set: ada "orang asing"

Di setiap kelompok gambar (**batch**, berisi 64 gambar) **separuhnya** adalah gambar dari luar 1.000 kelas, misalnya pemandangan (Places365), tekstur, atau tumbuhan. Ini disebut **unknown** atau **OOD** (*out-of-distribution*). Separuh lainnya adalah **known** (kelas ImageNet yang ikut rusak).

### 2.5 Jadi ada dua tugas sekaligus

| Tugas | Pertanyaan | Diukur dengan |
|---|---|---|
| Klasifikasi | "Kalau ini known, kelasnya apa?" | ACC |
| Deteksi | "Ini known atau unknown?" | AUROC |

Gabungan keduanya diukur dengan **H-score**. Setting lengkapnya bernama **Open-Set Continual Test-Time Adaptation (OCTTA)**.

---

## 3. Bahan dasar: gambar, angka, vektor

- **Gambar = tabel angka.** Gambar 224 × 224 piksel, tiap piksel punya 3 angka (merah, hijau, biru). Totalnya 224 × 224 × 3 = **150.528 angka**.
- **Vektor** = deretan angka. Contoh: [0.2, −1.3, 0.7] adalah vektor berdimensi 3. Model bekerja dengan vektor berdimensi **768**.
- **Norma (panjang) vektor** ‖v‖ = √(v₁² + v₂² + … ). Untuk v = [3, 4], ‖v‖ = √(9 + 16) = 5.
- **Rata-rata (μ)** dan **simpangan baku (σ)** dihitung **per dimensi** atas sekumpulan vektor.
  - μ = "titik tengah" sekumpulan data.
  - σ = "seberapa menyebar" data itu.
- **Kemiripan kosinus** cos(a, b) = (a·b)/(‖a‖‖b‖), nilainya antara −1 dan 1. Nilai 1 berarti searah, 0 berarti tegak lurus.
  - Contoh: a = [1, 0] dan b = [1, 1] memberi cos = 1/(1·1.414) = 0.707.

---

## 4. Vision Transformer (ViT-B/16) langkah demi langkah

Model kita: **ViT-B/16** (versi timm `augreg2_in21k_ft_in1k`), dilatih dulu pada ImageNet. Di seluruh penelitian, **semua bobotnya dibekukan** (tidak boleh berubah).

```
gambar 224×224×3
   │  (1) potong jadi kotak 16×16  →  14 × 14 = 196 potongan (patch)
   ▼
196 patch, masing-masing 16×16×3 = 768 angka
   │  (2) patch embedding: tiap patch dikali matriks → vektor 768
   ▼
196 token patch (masing-masing 768 angka)
   │  (3) tambahkan token CLS di depan + position embedding (penanda posisi)
   ▼
[CLS, patch1, …, patch196]  = 197 token
   │  (4) sisipkan 8 token PROMPT tepat setelah CLS   ← bagian yang kita latih
   ▼
[CLS, p1, …, p8, patch1, …, patch196] = 205 token × 768
   │  (5) 12 blok Transformer (beku)
   ▼
205 token keluaran
   │  (6) ambil HANYA token CLS keluaran, lewati LayerNorm terakhir
   ▼
φ(x) ∈ ℝ^768   (fitur CLS)
   │  (7) head linear: z = W φ + b
   ▼
z ∈ ℝ^1000  (logit, satu angka per kelas)
```

**Apa yang terjadi di satu blok Transformer?**

1. **Self-attention.** Setiap token "melihat" semua token lain dan mengambil informasi dari yang relevan. Bobot perhatiannya dihitung dari kemiripan antar-token.
2. **MLP.** Tiap token diolah sendiri-sendiri dengan jaringan kecil.
3. Ada *LayerNorm* (menormalkan skala angka) dan *residual* (menambahkan input ke output supaya informasi lama tidak hilang).

Setelah 12 blok, setiap token sudah "mendengar" token lain berulang kali.

---

## 5. Token CLS: dari mana, ke mana, untuk apa

- **Asal.** CLS adalah **vektor yang dipelajari** saat model dilatih (bagian dari bobot ViT, beku). CLS **bukan** potongan gambar. Ia diletakkan di posisi paling depan.
- **Tugas.** CLS ibarat **ketua kelas yang mencatat ringkasan**. Di setiap blok, lewat self-attention, CLS **mengumpulkan informasi dari semua patch dan semua prompt**.
- **Arah aliran maju (forward):** posisi 0 di input → naik melewati blok 1, 2, …, 12 (di tiap blok ia menyerap informasi token lain) → keluar di posisi 0 → LayerNorm → menjadi **φ(x)** (768 angka) → masuk ke **head** → logit.
- **Kenapa hanya CLS yang dipakai?** Head klasifikasi ViT memang dilatih membaca CLS. Token patch keluaran tidak dipakai head.
- **Di penelitian kita, φ(x) dipakai untuk tiga hal:**
  1. menghitung **logit** (prediksi),
  2. menghitung **jarak ke prototipe kelas** (routing, bagian 10),
  3. menghitung **rata-rata dan simpangan baku fitur** (loss, bagian 10).
- **Bagaimana prompt memengaruhi CLS?** Prompt tidak menyentuh CLS secara langsung. Prompt ikut "dilihat" CLS di self-attention setiap blok. Mengubah prompt mengubah apa yang diserap CLS, sehingga **φ(x) ikut berubah**. Itulah satu-satunya "tuas" yang kita punya.

---

## 6. Dari CLS ke jawaban: logit, softmax, prediksi

### 6.1 Logit

Head beku: **z = W φ + b**, dengan W berukuran 1000 × 768 dan b berukuran 1000.
- z_c = **skor mentah** kelas c.
- Baris ke-c dari W, yaitu **w_c**, bisa dianggap sebagai **"wakil" (prototipe) kelas c**.

### 6.2 Softmax (mengubah skor jadi peluang)

  softmax(z)_c = e^{z_c} / Σ_{j=1}^{1000} e^{z_j}

Hasilnya selalu positif dan totalnya 1.

> **Contoh angka (3 kelas):** z = [2, 1, 0].
> e² = 7.39, e¹ = 2.72, e⁰ = 1, total 11.11.
> Softmax = [0.665, 0.245, 0.090]. Prediksinya **kelas 1** (peluang terbesar).

### 6.3 Prediksi

  ŷ = argmax_c softmax(z)_c, yaitu kelas dengan peluang terbesar.

### 6.4 Entropi (ukuran "ragu-ragu")

  H(p) = −Σ p_c log p_c.

Entropi besar berarti model ragu (peluang menyebar), entropi kecil berarti model yakin. DOCO memakai entropi sebagai skor unknown: makin ragu, makin dianggap unknown.

---

## 7. Visual prompt: satu-satunya bagian yang boleh berubah

- **Prompt** = 8 vektor × 768 angka = **6.144 angka** yang disisipkan setelah CLS (bagian 4, langkah 4).
- Dimulai dengan angka acak kecil, seragam antara −0.0625 dan +0.0625. Panjang (norma) awalnya sekitar **2.8**.
- Prompt **tidak punya penanda posisi**, karena disisipkan setelah *position embedding*.
- Prompt **hanya di input** (disebut *shallow prompt*). Di blok-blok berikutnya, posisi prompt hanyalah token biasa yang ikut diolah.
- **Mengapa prompt?** Bobot ViT ada **±86 juta** angka. Mengubahnya tanpa label berbahaya dan mahal. Prompt cuma 6.144 angka, jadi murah, aman, dan bisa dikembalikan.
- **Seed** = angka awal pembangkit acak. Prompt dengan seed berbeda punya angka awal berbeda. Ini penting untuk "beberapa jalur" (bagian 13).

---

## 8. Loss, gradien, dan backpropagation (tanpa takut)

### 8.1 Loss = "nilai kesalahan" yang ingin dikecilkan

Kita tidak punya label. Jadi loss kita tidak bertanya "tebakannya benar atau salah?", melainkan:

> **"Apakah fitur gambar sekarang masih terlihat seperti fitur gambar bersih (sumber)?"**

Kalau kabut membuat fitur melenceng dari kebiasaan sumber, loss besar. Kita ubah prompt supaya fitur kembali ke kebiasaan sumber.

### 8.2 Gradien = "arah turun paling curam"

Bayangkan berdiri di bukit berkabut dan ingin turun ke lembah (loss kecil). Kamu meraba kemiringan tanah di bawah kaki: itulah **gradien**.

- **Gradien g = ∂𝓛/∂p**: untuk **setiap** dari 6.144 angka prompt, gradien menjawab "kalau angka ini dinaikkan sedikit, loss naik atau turun, dan seberapa banyak?".
- Melangkah **berlawanan** arah gradien membuat loss turun: p ← p − η·g, dengan η (eta) = besar langkah (*learning rate*).

> **Contoh angka (1 dimensi):** 𝓛(p) = (p − 3)². Di p = 5, gradien = 2·(5 − 3) = 4 (positif, artinya menaikkan p menaikkan loss).
> Dengan η = 0.1: p_baru = 5 − 0.1·4 = 4.6. Loss turun dari 4 ke 2.56.

### 8.3 Backpropagation: bagaimana gradien sampai ke prompt

Aliran **maju** (forward): prompt → 12 blok → CLS → φ → loss.
Aliran **mundur** (backward): loss → φ → CLS → turun lewat blok 12, 11, …, 1 → sampai ke posisi token prompt.

- Gradien **melewati** semua blok, karena bobotnya ikut menentukan bagaimana prompt memengaruhi CLS.
- Tetapi bobot itu **tidak diubah** (beku). **Yang diubah hanya prompt.**
- Di gambar kerangka kita, ini digambar sebagai **panah merah putus-putus ke bawah** menuju token prompt (🔥 = dilatih, ❄ = beku).

---

## 9. Optimizer: SGD, Adam, AdamW, dan "langkah sign"

### 9.1 SGD (paling sederhana)

  p ← p − η·g.

Masalahnya, gradien dari satu batch **berisik**. Satu batch cuma 64 gambar, dan setengahnya mungkin unknown.

### 9.2 Adam dan AdamW (punya "ingatan")

Adam menyimpan dua catatan untuk tiap angka prompt:

  m_t = β₁·m_{t−1} + (1 − β₁)·g_t        ← rata-rata arah gradien (momen pertama)
  v_t = β₂·v_{t−1} + (1 − β₂)·g_t²       ← rata-rata kuadrat gradien (momen kedua)

dengan β₁ = 0.9 dan β₂ = 0.999. Lalu koreksi bias di awal: m̂ = m/(1 − β₁ᵗ) dan v̂ = v/(1 − β₂ᵗ). Langkahnya:

  p_{t+1} = (1 − η·λ)·p_t − η · m̂_t / (√v̂_t + ε)

dengan λ = 0.01 (*weight decay*, menarik angka sedikit ke nol: ini huruf "W" pada AdamW) dan ε = 10⁻⁸ (pencegah pembagian nol).

**Intuisi.** m̂/√v̂ adalah "arah rata-rata dibagi besar rata-rata".
- Angka prompt yang gradiennya **konsisten** (selalu ke arah yang sama) mendapat |m̂|/√v̂ ≈ 1, artinya **langkah penuh**.
- Angka yang gradiennya **bolak-balik** (derau) mendapat m̂ ≈ 0 walaupun v̂ besar, artinya **langkah kecil**.

Dengan begitu derau teredam secara otomatis.

### 9.3 "Langkah sign": masalah tersembunyi di DOCO

DOCO **membuat ulang** AdamW di **setiap batch**, sehingga m₀ = v₀ = 0 setiap kali. Pada langkah pertama (t = 1):

  m₁ = 0.1·g, v₁ = 0.001·g², lalu setelah koreksi bias m̂ = g dan v̂ = g², sehingga
  Δp = −η · g/(|g| + ε) ≈ **−η · sign(g)**.

Artinya **setiap angka prompt selalu bergerak tepat ±0.1**, tidak peduli gradiennya besar, kecil, yakin, atau berisik.

> **Contoh angka:** g = [5.0, 0.001, −0.002]. Dengan η = 0.1, langkah DOCO ≈ [−0.1, −0.1, +0.1].
> Gradien 0.001 yang hampir nol (praktis derau) tetap digerakkan **sama besar** dengan gradien 5.0.

Panjang langkah DOCO selalu 0.1 × √6144 = **7.84** per batch [ASLI, terukur di kode]. Bandingkan dengan panjang prompt awal yang hanya 2.8. Jadi prompt **berjalan acak dengan langkah besar**, dan inilah sumber **variansi tinggi**.

### 9.4 Perbaikan kita: AdamW persisten + penyetaraan langkah (γ)

- **Persisten.** State (m, v, step) **dibawa** ke batch berikutnya dan ke domain berikutnya, tidak pernah di-reset. Derau antar-batch teredam.
- **Masalah baru:** dengan ingatan, langkah rata-rata menjadi **jauh lebih kecil** (terukur ≈ 1.2 vs 7.8). Akibatnya model nyaris tidak beradaptasi. Ini terbukti di eksperimen **PO** yang gagal (bagian 16).
- **Solusi: γ = 6.5.** Laju belajar dikali γ: η′ = γ·η = 0.65. Nilai γ adalah **rasio median panjang langkah DOCO terhadap langkah persisten**, ditetapkan **sekali** sebelum evaluasi apa pun. Dengan begitu besar langkah rata-rata kedua cara **setara**, dan perbedaannya murni karena "langkah yang lebih cerdas".
- Batch pertama (*bootstrap*, 50 langkah) tetap memakai η asli seperti DOCO. State AdamW hasil bootstrap ikut dibawa.

---

## 10. DOCO (metode pembanding) secara lengkap

DOCO = *DOmain COmpensation* (Yang dkk., CVPR 2026). Langkahnya di setiap batch:

### 10.1 Statistik sumber (sekali, sebelum ujian)

Ambil citra ImageNet bersih dan lewatkan ke ViT **tanpa prompt**. Simpan hanya citra yang modelnya **yakin** (entropi < ln(1000)/2 − 1). Kumpulkan **300 fitur CLS**, lalu hitung per dimensi:

  μ_S = rata-rata (768 angka), σ_S = simpangan baku (768 angka).

Ini adalah **"kebiasaan normal"** fitur gambar bersih, dan menjadi **target tetap** selama ujian.

### 10.2 Routing: memisahkan kandidat known dan unknown (tanpa label)

1. **Skor jarak prototipe:**

     d(x) = 100 · (1 − max_c cos(φ(x), w_c))

   Kalau fitur gambar **mirip** salah satu wakil kelas w_c, cos-nya besar sehingga d kecil (kemungkinan **known**). Kalau tidak mirip kelas mana pun, d besar (kemungkinan **unknown**).
   > **Contoh:** max cos = 0.46 → d = 54. Max cos = 0.37 → d = 63.
2. **FIFO 512.** Skor d dimasukkan ke antrean berkapasitas 512. Kalau penuh, skor **tertua dibuang** (*first in, first out*). Antrean ini memberi "ingatan" lintas batch.
3. **K-Means (k = 2).** Semua skor di antrean dikelompokkan menjadi 2 kelompok berdasarkan nilainya.
   - Kelompok dengan **pusat lebih rendah** dianggap **ID/known**, sehingga sampel batch ini yang masuk ke situ menjadi **Â** (kandidat ID).
   - Sisanya menjadi **R̂** (kandidat OOD).
4. Pada batch **pertama**, prompt belum diadaptasi, jadi d(x) dihitung dari fitur **tanpa prompt**.

### 10.3 Loss DOCO (hanya pada kandidat ID Â)

Hitung fitur CLS **dengan prompt** untuk semua sampel di Â, lalu rata-rata μ̂ dan simpangan baku σ̂-nya (per dimensi):

  𝓛_stat = ‖μ̂ − μ_S‖₂ + ‖σ̂ − σ_S‖₂        ← "kembalikan fitur ke kebiasaan sumber"
  𝓛_reg  = ‖sim(Z_prompt) − sim(Z_raw)‖_F    ← "jangan merusak hubungan antar-gambar"
  𝓛      = 𝓛_stat + β·𝓛_reg, dengan β = 0.5

- **sim(Z)** = tabel kemiripan kosinus antar semua pasangan sampel di batch.
- Z_raw = fitur **tanpa prompt**.
- ‖·‖_F = akar jumlah kuadrat semua isi tabel.

𝓛_reg mencegah prompt membuat semua gambar terlihat sama hanya demi mencocokkan rata-rata.

> **Contoh angka (2 dimensi):** μ_S = [1, 2], μ̂ = [1.5, 1.0], sehingga ‖μ̂ − μ_S‖ = √(0.25 + 1) = 1.12.
> Gradien menyuruh prompt menggeser fitur supaya μ̂ mendekati [1, 2].

### 10.4 Update dan prediksi

1. **Satu langkah AdamW** yang dibuat ulang (jadi langkah sign, bagian 9.3).
2. **Kandidat ID** diprediksi dengan prompt **sebelum** update. **Kandidat OOD** diprediksi dengan prompt **sesudah** update.
3. **Skor unknown** = entropi. Prompt yang sama dipakai untuk **dua tugas sekaligus**.

---

## 11. Cara menilai: ACC, AUROC, H-score

### 11.1 ACC (akurasi known)

  ACC = (jumlah gambar known yang tebakan kelasnya benar) / (jumlah gambar known).

Gambar unknown tidak ikut dihitung di ACC.

### 11.2 AUROC (kemampuan membedakan known vs unknown)

Arti paling mudah: **ambil 1 gambar known dan 1 gambar unknown secara acak. AUROC = peluang skor known lebih tinggi (lebih "known") daripada skor unknown.**
- 100% = selalu benar, 50% = seperti lempar koin.
- AUROC tidak butuh ambang (threshold).

> **Contoh:** skor known {9, 8, 7}, skor unknown {8.5, 6}. Ada 3 × 2 = 6 pasangan.
> Pasangan yang benar (known > unknown): 9>8.5, 9>6, 8>6, 7>6, jadi 4 pasangan. Salah: 8<8.5, 7<8.5.
> AUROC = 4/6 = 66.7%.

### 11.3 H-score (menggabungkan keduanya)

  H = 2·ACC·AUROC / (ACC + AUROC)    (rata-rata harmonik)

Rata-rata harmonik **menghukum ketimpangan**.
> **Contoh:** ACC 66, AUROC 86 → H = 2·66·86/152 = **74.7**. Rata-rata biasanya 76, sedangkan H lebih dekat ke nilai yang kecil.

### 11.4 Cara menghitung di penelitian ini

- Semua metrik dihitung **per domain**, lalu **dirata-ratakan atas 15 domain**.
- Diulang dengan **3 seed**, lalu dilaporkan **rata-rata ± simpangan baku**.
- Perbandingan **berpasangan** (seed sama dan domain sama).

---

## 12. Diagnosis: apa yang salah dengan DOCO

| Temuan | Bukti **[ASLI]** | Arti |
|---|---|---|
| Langkah sign berukuran tetap | Norma langkah 7.84 setiap batch, prompt awal 2.8 | Prompt "berjalan acak", menghasilkan variansi tinggi |
| Hasil berbeda antar-seed | DOCO 3 seed: H 72.16 / 71.69 / 72.33 | Klaim < ±0.5 H dari satu seed tidak dapat dipercaya |
| Memakai **semua** sampel untuk update menaikkan deteksi tetapi menurunkan klasifikasi | A0_ALL: AUROC energi 84.49 (+4.57), ACC turun | Dua tugas butuh **himpunan adaptasi berbeda**, menjadi ide **jalur terpisah** |
| Rata-rata beberapa trajektori menaikkan ACC walau anggotanya lebih buruk | Ensembel A0+PO: ACC +0.72 | Ada **variansi** yang bisa diredam, menjadi ide **ensembel** |
| Bottleneck ACC | 33.5% known ditolak routing, ACC kelompok ini hanya 38.5% (vs 81.6% yang diterima) | Batas atas kenaikan ACC dari cara update saja terbatas |

---

## 13. VRDD: metode kita, komponen per komponen

**Nama:** *Variance-Reduced Decoupled Detection*.
- "Decoupled Detection" = deteksi dipisahkan.
- "Variance-Reduced" = goyangan diredam.

```
                         ┌──────────── ViT-B/16 beku, dipakai bersama ────────────┐
batch 64 gambar ──►  prompt p(1) ─► CLS φ(1) ─► routing(1) ─► update hanya Â(1) ─► logit z(1) ─┐
                    prompt p(2) ─► CLS φ(2) ─► routing(2) ─► update hanya Â(2) ─► logit z(2) ─┼─► rata-rata softmax ─► ŷ
                    prompt p(3) ─► CLS φ(3) ─► routing(3) ─► update hanya Â(3) ─► logit z(3) ─┘
                    prompt p(det)► CLS φdet ─► routing(det) ─► update SEMUA sampel ─► logit zdet ─► energi ─► s(x)
                    semua update memakai AdamW persisten (state m, v dibawa), target μ_S, σ_S sama
```

### Komponen ① — Jalur terpisah (decoupling)

- **K jalur klasifikasi** (K = 3, atau K = 1 untuk versi hemat) dan **1 jalur deteksi**. Semuanya memakai **ViT yang sama**; bedanya hanya **prompt masing-masing**.
- Tiap jalur punya **routing sendiri** (FIFO dan K-Means sendiri), **loss sendiri**, **optimizer sendiri**. Tidak ada pertukaran informasi antarjalur.
- **Himpunan adaptasi (inti kontribusi):**
  - jalur klasifikasi: **𝒜⁽ᵏ⁾ = Â** (hanya kandidat known), supaya klasifikasi tidak tercemar unknown;
  - jalur deteksi: **𝒜^det = seluruh batch** (known dan unknown). Unknown sengaja ikut diselaraskan ke statistik sumber.
- **μ_S, σ_S** adalah **satu target tetap yang sama** untuk semua jalur, seperti kunci jawaban yang dipakai semua murid. Tapi setiap jalur menghitung μ̂, σ̂, dan loss-nya sendiri.

### Komponen ② — AdamW persisten (reduksi variansi di dalam satu jalur)

Lihat bagian 9.4: state dibawa terus, η′ = 6.5 × 0.1.

### Komponen ③ — Ensembel K jalur (reduksi variansi antarjalur)

  ŷ(x) = argmax_c (1/K) Σ_{k=1}^{K} softmax(z⁽ᵏ⁾(x))_c

Ini **rata-rata peluang** (*soft voting*). Bukan rata-rata logit, bukan voting suara terbanyak, bukan stacking/boosting (tidak ada yang dilatih).

> **Contoh (3 kelas):**
> jalur 1 = [0.50, 0.40, 0.10], jalur 2 = [0.30, 0.60, 0.10], jalur 3 = [0.45, 0.35, 0.20].
> Rata-ratanya [0.417, 0.450, 0.133], jadi **kelas B**. Voting suara terbanyak akan memilih A (2 lawan 1).
> Rata-rata peluang ikut menimbang **seberapa yakin** tiap jalur.

### Komponen ④ — Skor energi dari jalur deteksi

  s(x) = log Σ_{c=1}^{1000} e^{z_c^det(x)}    (*logsumexp*)

**Energi tinggi = known, energi rendah = unknown.**

> **Contoh:** z = [8, 1, 1] → s = log(e⁸ + 2e¹) ≈ 8.0 (tinggi, ada kelas yang jelas).
> z = [2, 1.8, 1.9] → s = log(e² + e^1.8 + e^1.9) ≈ 3.0 (rendah, tidak ada kelas yang menonjol).

- z^det **hanya** dipakai untuk s(x) dan **tidak pernah ikut ensembel ŷ**.
- Keduanya baru bertemu di akhir sebagai **pasangan keluaran (ŷ, s(x))** untuk dinilai (ACC dari ŷ, AUROC dari s).

### Biaya

- Setiap jalur = 1 forward + 1 update per batch. Jadi biaya ≈ **(K + 1) × DOCO**: K = 1 berarti 2×, K = 3 berarti 4×.
- Memori tambahan hanya prompt (6.144 angka per jalur) dan state optimizernya.

---

## 14. Satu batch VRDD dari awal sampai akhir

Untuk setiap batch 𝓑_t (64 gambar), dan untuk setiap jalur j ∈ {1, …, K, det}:

1. Prompt jalur j sudah pernah di-bootstrap?
   - Ya: fitur routing = CLS **dengan** p⁽ʲ⁾.
   - Tidak (batch pertama): CLS **tanpa** prompt.
2. Hitung d(x) untuk 64 gambar, masukkan ke FIFO jalur j (maks. 512).
3. K-Means (k = 2) pada isi FIFO: hasilnya Â⁽ʲ⁾ (kandidat ID) dan R̂⁽ʲ⁾.
4. Tentukan himpunan adaptasi: 𝒜 = Â⁽ʲ⁾ untuk jalur klasifikasi, 𝒜 = 𝓑_t untuk jalur deteksi.
5. Kalau |𝒜| ≤ 1: tidak ada update, prompt tetap.
6. Hitung fitur tanpa prompt Z_raw dan tabel kemiripannya (tanpa gradien).
7. Batch pertama: **bootstrap** 50 langkah AdamW dengan η = 0.1, simpan state.
8. Batch berikutnya:
   1. forward 𝒜 dengan p_t, dapat φ dan logit (logit ini = keluaran untuk sampel 𝒜);
   2. hitung 𝓛 = 𝓛_stat + 0.5·𝓛_reg;
   3. backward, dapat gradien g;
   4. **1 langkah AdamW persisten** (η′ = 0.65), dapat p_{t+1}; simpan state.
9. Sampel R̂ (jalur klasifikasi) diprediksi dengan p_{t+1}. Pada jalur deteksi seluruh sampel sudah di 𝒜, jadi semua logitnya dari langkah 8.1.
10. Setelah semua jalur selesai:
    - ŷ = argmax rata-rata softmax dari K jalur klasifikasi;
    - s(x) = energi jalur deteksi.
11. Simpan logit, ŷ, s(x), keputusan routing, loss, panjang langkah, waktu.
12. Akhir domain: hitung ACC, AUROC, H **(label dipakai hanya di sini)**. Lanjut domain berikutnya **tanpa reset** (prompt, state AdamW, dan FIFO dibawa).

Flowchart lengkapnya ada di `figures/VRDD_flowchart.drawio`.

---

## 15. Data dan skenario uji

| Kelompok | Dataset | Peran |
|---|---|---|
| Sumber (known) | ImageNet-1K | 1.000 kelas; statistik sumber dari 300 citra |
| Known yang rusak | ImageNet-C (15 corruption, severity 5); ImageNet-L / LAION-C (6 distorsi, severity 3) | Pergeseran domain |
| Unknown / OOD | **Places365** (pengembangan), Textures, iNaturalist, SUN, NINCO, SSB-Hard (*near-OOD*, paling mirip ImageNet) | Gambar di luar 1.000 kelas, diberi kerusakan yang sama |

- 15 corruption ImageNet-C, dalam 4 kelompok:
  - noise: gaussian, shot, impulse;
  - blur: defocus, glass, motion, zoom;
  - cuaca: snow, frost, fog, brightness;
  - digital: contrast, elastic, pixelate, JPEG.
- Rasio known:unknown = **1:1**. Contoh Places: **9.984 gambar per domain** (4.992 + 4.992), jadi **149.760 per aliran**.
- Total skenario Bab 3: 15 × 6 + 6 × 6 = **126 kondisi**.
- **Aturan penting:** semua keputusan desain hanya boleh memakai **Places365** (aliran pengembangan). Lima aliran OOD lain dan LAION-C adalah **held-out**, yaitu ujian "segel" setelah konfigurasi dibekukan. Ini mencegah kita "menyetel" metode supaya pas di data uji.

---

## 16. Perjalanan eksperimen: yang gagal dan yang berhasil

Semua di Places365. Δ dibanding DOCO. Setiap eksperimen punya protokol yang ditulis **sebelum** dijalankan.

| No | Ide (bahasa sederhana) | Hasil **[ASLI]** | Pelajaran |
|---|---|---|---|
| 1 | **PO:** AdamW persisten tanpa penyetaraan langkah | ACC −0.24, AUROC −1.28 | Langkah jadi terlalu kecil (1.2 vs 7.8), model kurang beradaptasi |
| 2 | **ML:** samakan statistik di 12 layer, bukan hanya layer terakhir | ACC −3.17 | Merusak klasifikasi; ditolak |
| 3 | **PO_ML:** gabungan 1 dan 2 | ACC −5.02 (5 domain) | Dihentikan lebih awal |
| 4 | **SS:** statistik sumber dari 1.865 citra (lebih akurat) | H +0.46 | Masih dalam derau seed |
| 5 | **SS10:** statistik dari 10 citra per kelas | H +0.26 | Prediksi "makin akurat makin bagus" gagal, jadi bukan mekanisme utama |
| 6 | **A0_ALL:** DOCO tapi update pakai **semua** sampel | AUROC energi 84.49 (+4.57), ACC turun | Deteksi suka unknown ikut diselaraskan, lahir **jalur deteksi** |
| 7 | **Ensembel** beberapa trajektori | ACC +0.7 s.d. +1.5 | Ada variansi yang bisa diredam, lahir **ensembel** |
| 8 | **EMA iterasi prompt** (rata-rata prompt dari waktu ke waktu) | ACC −0.34 s.d. −1.27 | Prompt berurutan terlalu mirip, rata-ratanya basi; ditolak |
| 9 | **Flip TTA** (gambar dibalik kiri-kanan) | ACC +0.32 | Kecil; tidak dipakai |
| 10 | **PO_LR:** AdamW persisten **+ γ = 6.5** | 3 seed: **ACC +1.22 ± 0.35** (+1.20, +1.57, +0.88) | **Diterima** sebagai jalur klasifikasi |
| 11 | **PO_LR_ALL:** jalur deteksi dengan AdamW persisten | AUROC energi **86.64** vs 84.49, lebih baik di **15/15** domain | **Diterima** sebagai jalur deteksi |
| 12 | **MW:** momen berbobot skor routing untuk jalur deteksi | AUROC −0.42 vs versi biasa | Ditolak |
| 13 | **SE:** head internal ViT (self-ensemble) | ACC −2.06 | Head internal runtuh di kerusakan berat; ditolak |

**Mengapa banyak yang gagal itu justru bagus untuk disertasi?** Setiap kegagalan **menyingkirkan penjelasan alternatif**:
- "bukan karena statistik sumbernya bising" (SS10);
- "bukan karena langkahnya kurang kecil" (PO);
- "bukan karena tambahan layer" (ML).

Yang tersisa adalah **mekanisme yang benar-benar teruji**.

**Insiden teknis yang ditangani dengan jujur:**
- Run PO_LR pertama **diblokir otomatis** oleh pemeriksaan paritas, karena γ ikut diterapkan pada bootstrap. Bug diperbaiki, dan run yang salah diarsipkan tanpa dilihat hasilnya.
- Komputer **mati terjadwal** di tengah run. Domain yang sudah selesai diverifikasi dengan hash, domain yang terpotong diarsipkan, dan run dilanjutkan.

---

## 17. Hasil akhir dan cara membacanya

### 17.1 Tabel utama — Places365, 3 seed **[ASLI]**

| Konfigurasi | Biaya | ACC | AUROC | H | ΔH |
|---|---|---|---|---|---|
| DOCO (entropi) | 1× | 65.51 ± 0.39 | 80.37 ± 0.78 | 72.06 ± 0.33 | – |
| DOCO, skor diganti energi | 1× | 65.51 ± 0.39 | 81.46 ± 0.77 | 72.48 ± 0.30 | +0.42 |
| DOCO ensembel 3 seed | 3× | 67.05 | 82.28 | 73.78 | +1.72 |
| + AdamW persisten saja | 1× | 66.72 ± 0.46 | – | – | – |
| + jalur deteksi saja | 2× | 65.51 ± 0.39 | 86.40 ± 0.26 | 74.38 ± 0.34 | +2.32 |
| **VRDD K = 1** | 2× | **66.72 ± 0.46** | **86.40 ± 0.26** | **75.18 ± 0.33** | **+3.12** |
| **VRDD K = 3** | 4× | **67.92** | **86.40 ± 0.26** | **75.96 ± 0.10** | **+3.90** |

**Cara membaca baris per baris:**
1. **Ganti skor saja** (baris 2) hanya +0.42 H. Jadi kenaikan VRDD **bukan** sekadar karena memakai energi.
2. **Tambah komputasi 3× dengan ensembel DOCO** (baris 3) hanya +1.72 H, sedangkan **VRDD K = 1 dengan 2×** mencapai +3.12. Jadi kenaikan **bukan** sekadar karena komputasi lebih banyak.
3. **AdamW persisten** (baris 4) menyumbang ACC, dan **jalur deteksi** (baris 5) menyumbang AUROC. Keduanya **saling melengkapi**: gabungannya (baris 6) adalah yang terbaik.
4. **K = 3** menambah ACC (+1.2 lagi) dengan biaya 2× lebih besar dari K = 1.
5. Konsistensi: ΔH per seed K = 1 = **+3.38, +3.40, +2.56**, jadi bukan kebetulan satu seed.
6. "± 0.33" artinya simpangan baku antar-3 seed. Selisih +3.12 jauh lebih besar dari itu.

### 17.2 Held-out (dibekukan, seed 1) **[ASLI]**

| Aliran | ΔACC | ΔAUROC | ΔH | Domain dengan H naik |
|---|---|---|---|---|
| Textures | +0.50 | +5.35 | +2.33 | 14/15 |
| iNaturalist | +1.04 | +2.25 | +1.50 | 14/15 |
| SUN | +1.16 | +5.40 | +2.66 | 15/15 |
| NINCO | +1.11 | +1.92 | +1.45 | 13/15 |
| SSB-Hard (near-OOD) | +0.83 | **−0.36** | +0.20 | 7/15 |

**Artinya:**
- Metode yang disetel **hanya** di Places tetap menaikkan H di **semua** aliran lain. Ini bukti **generalisasi**.
- AUROC naik besar pada OOD yang **jauh berbeda** (tekstur, pemandangan), lebih kecil pada NINCO, dan **tidak naik** pada SSB-Hard yang paling mirip kelas ImageNet.
- Pada iNaturalist AUROC DOCO sudah 96.4, sehingga ruang naiknya sempit (+2.25).

### 17.3 Jalur klasifikasi 3 seed di held-out (ACC) **[ASLI]**

| Aliran | Seed 1 | Seed 2 | Seed 3 | Rata-rata | DOCO (seed 1) |
|---|---|---|---|---|---|
| Textures | 65.87 | 66.02 | 66.49 | 66.13 | 65.37 |
| iNaturalist | 66.47 | 65.98 | 66.84 | 66.43 | 65.42 |
| SUN | 66.51 | 65.96 | 66.49 | 66.32 | 65.35 |
| SSB-Hard | 66.62 | 66.70 | 66.48 | 66.60 | 65.79 |
| NINCO | 66.64 | 66.45 | 66.25 | 66.45 | 65.53 |

ACC stabil antar-seed. Pembanding DOCO seed 2–3 di held-out **belum** dijalankan, jadi selisih 3-seed resmi belum boleh diklaim.

### 17.4 Terhadap target +4

| | K = 1 | K = 3 | Status |
|---|---|---|---|
| ACC | +1.21 | +2.41 | Belum |
| AUROC | +6.03 | +6.03 | **Tercapai** |
| H | +3.12 | +3.90 | Mendekati |

---

## 18. Mengapa metode ini bekerja (bukti mekanisme)

### 18.1 Jalur deteksi: unknown "dikecilkan" sehingga energinya turun **[ASLI]**

| Ukuran (Places, seed 1) | Known | Unknown |
|---|---|---|
| Perubahan panjang fitur | −1.8% | **−10.6%** |
| Jarak ke statistik sumber | 3.02 → 3.70 | 6.91 → 5.07 |
| Separasi energi d′ | 1.26 → **1.49** | |

**Penjelasan bertahap:**
1. Unknown awalnya **paling jauh** dari statistik sumber (6.91 vs 3.02).
2. Loss 𝓛_stat menghitung rata-rata dan sebaran **seluruh batch**. Sampel yang paling menyimpang menyumbang selisih terbesar, sehingga gradien **paling banyak menarik unknown**.
3. Menarik unknown ke "kebiasaan sumber" ternyata **menyusutkan panjang fiturnya** (−10.6%), sedangkan known hampir tetap (−1.8%).
4. Logit z = Wφ + b. Fitur yang lebih pendek menghasilkan logit lebih kecil, sehingga **energi (logsumexp) lebih rendah**.
5. Energi unknown turun lebih banyak daripada known, jadi kedua kelompok **lebih terpisah**:
   - d′ = (rata-rata energi known − rata-rata energi unknown) / akar rata-rata varians keduanya, naik dari 1.26 ke 1.49;
   - AUROC energi per domain naik dari 80.9 ke 86.6.
6. Mengapa tidak dipakai untuk klasifikasi juga? Karena update dengan unknown **menurunkan ACC** (bukti A0_ALL). Maka dipisah: deteksi memakai jalur ini, klasifikasi tidak.

Gambar distribusi energi asli: `figures/energy_doco_vs_vrdd.png`.

### 18.2 Ensembel: kenaikan datang dari sampel yang "diperdebatkan" **[ASLI]**

| Berapa jalur yang tidak setuju | Porsi sampel known | Galat turun |
|---|---|---|
| Semua setuju (0/3) | 73.3% | 0.00 pp |
| 1 dari 3 beda | 17.7% | **6.22 pp** |
| 2 dari 3 beda | 8.7% | **4.30 pp** |

- Kalau semua jalur setuju, rata-rata tidak mengubah apa-apa. Perbaikan hanya terjadi ketika jalur **berbeda pendapat**: rata-rata peluang "mengoreksi" jalur yang sedang goyang. Inilah **reduksi variansi**.
- **Dekomposisi ambiguitas** (rumus klasik ensembel):

    galat ensembel = galat rata-rata anggota − keragaman antaranggota
    0.4509 = 0.4662 − 0.0153 (skor Brier pada known)

  Ensembel **pasti** tidak lebih buruk dari rata-rata anggotanya, dan makin beragam anggotanya makin besar untungnya.

### 18.3 AdamW persisten: derau antar-batch teredam

- Kenaikan ACC **membesar sepanjang aliran**. Pada seed 2: domain awal ≈ 0, domain akhir +2.5 s.d. +5.2. Ini sesuai dengan state optimizer yang makin "berpengalaman".
- AUROC jalur ini sendiri tidak naik (−0.68). Itu tidak masalah, karena deteksi sudah ditangani jalur lain.

---

## 19. Batasan yang harus diakui

1. **Near-OOD (SSB-Hard).** AUROC tidak naik (−0.36). Unknown yang sangat mirip kelas ImageNet **tidak cukup menyimpang** dari statistik sumber, sehingga tidak "ditarik" dan tidak tersusut.
2. **ACC +4 belum tercapai.** Bottleneck-nya known yang ditolak routing (33.5%, ACC 38.5%). Cara update saja tidak cukup untuk memperbaikinya.
3. **Biaya 2–4×** DOCO.
4. **Held-out penuh baru seed 1.** DOCO dan jalur deteksi seed 2–3 di held-out, serta LAION-C, belum dijalankan. Uji statistik (Wilcoxon + koreksi Holm) belum dihitung.
5. **Bukan "metode pertama yang pernah memisahkan"**. Klaim kita adalah *kontribusi yang diuji*: pemisahan **himpunan adaptasi**, pemanfaatan unknown sebagai **sinyal deteksi**, dan reduksi variansi **trajektori**, semuanya dengan bukti ablasi.

---

## 20. Latihan menjawab pertanyaan profesor

**T: Apa kebaruannya dibanding DOCO?**
J: DOCO memakai satu prompt untuk dua tugas dan membuang unknown dari adaptasi. Kami (1) memisahkan jalur dengan **himpunan adaptasi berbeda**: klasifikasi hanya kandidat ID, deteksi seluruh batch; (2) memakai unknown sebagai **sinyal deteksi** lewat penyusutan norma fitur dan energi; (3) **meredam variansi** trajektori dengan AdamW persisten dan ensembel. Setiap komponen punya ablasi dan kontrol.

**T: Bukankah ini cuma ensemble biasa? Kenaikannya karena compute?**
J: Tidak. Ensembel DOCO 3× hanya +1.72 H, sedangkan VRDD K = 1 dengan 2× mencapai +3.12 H. Mengganti skor saja hanya +0.42. Kontrol compute setara (C1) tetap dijadwalkan.

**T: Kenapa AdamW, bukan SGD atau optimizer lain? Kenapa tidak Optuna?**
J: Masalah yang didiagnosis adalah **state yang di-reset**, yang menghasilkan langkah sign. AdamW persisten memperbaiki tepat itu, dan γ menyetarakan besar langkah sehingga perbandingannya adil. SGD-momentum persisten akan diuji sebagai kontrol (C3). Penyetelan hiperparameter otomatis tidak menjawab mekanisme dan berisiko *overfit* ke aliran pengembangan.

**T: Dari mana γ = 6.5? Apakah disetel di data uji?**
J: Dari rasio median panjang langkah DOCO terhadap langkah persisten di batch awal aliran pengembangan. Ditetapkan **sekali**, sebelum evaluasi apa pun, dan tidak disetel di held-out.

**T: Kenapa skor energi, bukan entropi?**
J: Mekanisme jalur deteksi bekerja lewat **penyusutan norma fitur**, dan energi (logsumexp) sensitif langsung terhadap besar logit. Entropi hanya melihat bentuk distribusi peluang. Ganti skor tanpa jalur deteksi hanya +1.09 AUROC.

**T: Apakah label dipakai?**
J: Tidak, selama adaptasi. Label hanya dipakai menghitung metrik setelah domain selesai.

**T: Bagaimana Anda tahu ini tidak kebetulan?**
J: Ada empat lapis bukti:
1. 3 seed dengan ΔH per seed +3.38, +3.40, +2.56;
2. per domain ACC dan AUROC naik di 15/15 domain (seed 1);
3. 5 aliran held-out yang tidak dipakai saat merancang;
4. analisis mekanisme yang memprediksi **di mana** kenaikan terjadi (sampel yang diperdebatkan; unknown yang menyusut).

**T: Kenapa near-OOD gagal?**
J: Penyusutan hanya terjadi pada sampel yang **jauh** dari statistik sumber. Unknown near-OOD secara semantik dekat kelas ImageNet, sehingga statistiknya mirip known dan tidak "ditarik" lebih kuat. Ini batasan yang kami laporkan, dan perbaikannya butuh sinyal semantik tambahan.

**T: CLS itu apa dan bagaimana prompt mengubahnya?**
J: CLS adalah token ringkasan di posisi 0. Lewat self-attention di 12 blok ia menyerap informasi semua token, termasuk prompt. Output CLS setelah LayerNorm adalah fitur φ yang dibaca head. Mengubah prompt mengubah apa yang diserap CLS, sehingga φ, logit, dan statistik fitur ikut berubah. Gradien loss mengalir mundur dari φ melewati 12 blok (yang beku) sampai ke prompt, dan **hanya prompt yang diperbarui**.

**T: Apa arti H-score?**
J: Rata-rata harmonik ACC dan AUROC. Nilainya tinggi hanya jika **keduanya** tinggi, sehingga metode tidak bisa "curang" dengan mengorbankan salah satu tugas.

---

## 21. Kamus istilah

| Istilah | Arti sederhana |
|---|---|
| Domain shift | Data uji berbeda gaya dari data latih (kabut, derau, …) |
| TTA | Menyesuaikan model saat ujian tanpa label |
| Continual | Domain berganti terus, model tidak di-reset |
| Open-set | Ada gambar dari kelas yang tidak dikenal |
| Known / ID | Gambar dari 1.000 kelas ImageNet |
| Unknown / OOD | Gambar di luar 1.000 kelas |
| Far-OOD / near-OOD | Sangat berbeda / mirip dengan kelas ImageNet |
| Batch | Kelompok 64 gambar yang diproses bersama |
| ViT | Vision Transformer, model yang membagi gambar jadi potongan |
| Patch | Potongan gambar 16 × 16 piksel |
| Token | Vektor 768 angka yang mewakili satu patch / CLS / prompt |
| CLS | Token ringkasan; outputnya menjadi fitur φ |
| Prompt | 8 token yang bisa dilatih; satu-satunya bagian yang berubah |
| Logit z | Skor mentah per kelas |
| Softmax | Mengubah logit jadi peluang |
| Entropi | Ukuran keraguan prediksi |
| Energi | logsumexp logit; rendah berarti cenderung unknown |
| Loss | Nilai kesalahan yang dikecilkan |
| Gradien | Arah dan besar perubahan loss terhadap tiap parameter |
| Backpropagation | Menghitung gradien mundur dari loss ke parameter |
| Learning rate η | Besar langkah update |
| AdamW | Optimizer dengan ingatan arah (m) dan besar (v) gradien, plus weight decay |
| Langkah sign | Langkah ±η per angka, akibat optimizer di-reset |
| Persisten | State optimizer dibawa antar-batch |
| γ | Pengali learning rate (6.5) untuk menyetarakan besar langkah |
| Routing | Memisahkan kandidat known/unknown tanpa label |
| Prototipe w_c | Baris ke-c bobot head, wakil kelas c |
| FIFO | Antrean: yang masuk duluan dibuang duluan |
| K-Means | Mengelompokkan angka jadi k kelompok berdasarkan kedekatan |
| μ_S, σ_S | Rata-rata dan simpangan baku fitur gambar bersih (target) |
| Ensembel | Menggabungkan beberapa model/jalur |
| Variansi | Seberapa goyang hasil bila diulang |
| Seed | Angka awal acak; beda seed berarti beda titik awal |
| Ablasi | Mencabut satu komponen untuk melihat sumbangannya |
| Held-out | Data uji yang tidak boleh dipakai saat merancang |
| ACC / AUROC / H | Akurasi known / kemampuan membedakan / gabungan harmonik |
| d′ | Jarak dua distribusi dibagi sebarannya (makin besar makin terpisah) |
| Wilcoxon + Holm | Uji statistik berpasangan + koreksi untuk banyak perbandingan |

---

## 22. Lampiran: di mana file dan angka berada

| Hal | Lokasi |
|---|---|
| Kode DOCO asli | `imagenet/method/doco.py`, `imagenet/method/vpt.py` (PromptViT) |
| Harness VRDD | `research_integration/strong_method/run_sm5.py` (arm `PO_LR` = klasifikasi, `PO_LR_ALL` = deteksi) |
| Protokol beku | `research_integration/strong_method/PROTOCOL*.md` |
| Log riset | `research_integration/strong_method/RESEARCH_LOG.md` |
| Output run | `E:/DOCO_SM/runs/{main,seed2,seed3}/<aliran>/<arm>/<domain>/outputs.npz` |
| Tabel Places 3 seed | `research_integration/presentation/results_for_deck.py` |
| Held-out | `research_integration/strong_method/diag/d18_heldout.py` |
| Mekanisme deteksi | `research_integration/strong_method/diag/d13_detection_mechanism.py` |
| Ensembel & dekomposisi | `research_integration/strong_method/diag/d12_review_checks.py` |
| Gambar kerangka | `research_integration/figures/VRDD.drawio` (+ versi ringkas & flowchart) |
| Presentasi | `research_integration/presentation/VRDD_Progress_Deck.pptx` |
| Proposal Bab 1–3 | `research_integration/proposal/*.tex` |
| Ringkasan teknis | `research_integration/RINGKASAN_PENELITIAN_VRDD_20261118.md` |
