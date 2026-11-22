# Audit bukti VRDD sebelum sempro (2026-11-22)

Sumber: `research_integration/strong_method/RESEARCH_LOG.md`, `strong_method/diag/` (d11, d12, d13, d19, d20, d21, d22,
`CONFLICT_DIAG/REPORT.md`, `CONFLICT_DIAG/CAPACITY_CONTROL.md`), `strong_method/run_sm8.py`, `imagenet/method/doco.py`,
`FINAL_TABLES_VRDD.md`. Semua angka dari RTX 3060 kecuali disebut lain. Tidak ada GPU dijalankan dan tidak ada kode metode
diubah untuk audit ini. Dua analisis CPU baru atas output lama (`conflict_diag.py`, `capacity_control.py`) bersifat deskriptif
dan tidak dipakai untuk memilih konfigurasi.

Istilah: FILTERED = update hanya pada sampel yang lolos routing DOCO (A0, PO_LR). ALL = semua sampel batch ikut update
(A0_ALL, PO_LR_ALL; `run_sm8.py:143-150`). VRDD-1x = PO_LR prediksi + energi PO_LR (1 jalur). VRDD-2x = PO_LR prediksi +
energi PO_LR_ALL (2 jalur). **Tabel utama memakai K = 1 (tanpa ensemble prompt klasifikasi)**; K = 3 hanya ekstensi.
Unit statistik = (stream, domain) dirata-rata atas seed, kecuali disebut lain.

## Tabel ringkas

| ID | Keraguan | Status | Eksperimen pendukung | Temuan numerik | Kesimpulan sah | Tindak lanjut minimum | Prioritas |
|---|---|---|---|---|---|---|---|
| 1 | Gain pemisahan dari populasi update, bukan kapasitas | AUROC: TERBUKTI. H setara compute: TERBANTAH (IN-C setara, LAION kalah) | capacity_control.py; conflict_diag.py; d20 (C1) | Deteksi: 1 prompt ALL vs 2 prompt FILTERED: IN-C +1.63 (72/90, p 7e-10) dan +1.89 (78/90); LAION +2.73 (22/36, p 0.04) dan +2.01 (21/36, p 0.055). Tapi prompt kedua sebagai ensemble FILTERED memberi ACC lebih tinggi (IN-C 66.92/67.24 vs 66.44; LAION 25.35/26.25 vs 24.32). H setara-compute: lihat catatan C | Untuk AUROC, gain berasal dari populasi ALL, bukan kapasitas. Untuk H pada 2x compute, memakai prompt kedua sebagai ensemble FILTERED sama baiknya (IN-C) atau lebih baik (LAION) daripada jalur deteksi ALL | Lihat catatan C. Uji sistem gabungan 3x (ensemble FILTERED + jalur ALL) di CPU sebagai varian yang jujur | P0 |
| 2 | Mengapa ALL memperbaiki AUROC | TERBUKTI SEBAGIAN | conflict_diag D4; d13; SM6 (POMW_ALL) | Energi unknown 7.98 -> 7.54, known 8.77 -> 8.76, d' 1.64 -> 1.97 (IN-C, 3 seed). d13 (A0_ALL, Places s1): norma fitur unknown 32.0 -> 28.6, known 31.5 -> 30.9; jarak unknown ke source 6.9 -> 5.1. Near-OOD SSB-Hard: dAUROC +0.37 (IN-C), -0.63 (LAION). Pembobotan MW gagal (-0.42) | Empiris kuat. Mekanisme parsial: penyelarasan momen semua sampel ke statistik source mengerutkan fitur unknown lebih dari known. Tidak efektif untuk near-OOD | CPU dari logit tersimpan: AUROC MSP / max-logit / suhu T, norma logit known vs unknown. Cosine ke bobot classifier perlu fitur (tidak tersimpan) | P0 |
| 3 | Optimizer persisten vs perubahan lr | TERBUKTI SEBAGIAN | SM-1 PO; SM5 PO_LR 3 seed; SM8 PS_LR; E0034; A0X | PO (persisten, lr native): ACC -0.24. PO_LR (lr x 6.5 = rasio median langkah native/PO): +1.22 +- 0.35 (Places, 3 seed), +1.18 (IN-C 6 stream), +2.38 (LAION). PS_LR (SGD-momentum persisten, norma dikalibrasi 7.84): -1.27. Langkah setengah: tidak membantu. EMA iterate: ditolak | Gain butuh interaksi: momen AdamW persisten + langkah dikalibrasi ke ukuran median native. Persistensi saja, atau momentum SGD, tidak cukup | CPU: bandingkan distribusi norma langkah per batch PO_LR vs A0 dari log. Kontrol "AdamW reset + lr x 6.5" belum ada (langkahnya 6.5x native, jadi bukan kontrol yang setara) | P0 |
| 4 | Klaim "Variance-Reduced" | TERBUKTI SEBAGIAN (klaim perlu diganti) | d12 (Brier); d21; A0X; K-curve | Diversitas Brier 0.0153 dari 0.4662 (3.3%). Korelasi error antar-prompt 0.81-0.84 (DOCO 0.79-0.83). Both-wrong-same-label 69-74%. Ensemble gain +0.9..+1.3. Noise ACC per batch sd 7.9 pp ~ binomial, sama untuk DOCO dan VRDD. Variansi vektor update (Pers. 3.27) **tidak diukur** | Yang terukur: ensemble mengurangi komponen variansi kecil. Untuk K = 1 (tabel utama), "reduksi variansi" oleh momen persisten adalah hipotesis, bukan pengukuran | CPU jika log berisi norma per batch; arah update butuh logging GPU baru (pendek, dev) | P0 |
| 5 | VRDD vs ensemble DOCO setara compute | TERBUKTI SEBAGIAN | d20 (C1, 6 stream IN-C); final_tables | dH 2x vs DOCO 2-seed: Places +1.72, SUN +0.96, iNat +0.38, NINCO +0.31, SSB +0.08, Textures +0.09 (rata-rata +0.59). dH 4x: +1.99 / +1.36 / +0.77 / +0.36 / +0.20 / +0.15. dACC 2x ~0 (-0.41..+0.26). Runtime: DOCO 267 s/domain, VRDD-1x 1.00x, VRDD-2x 2.11x | Positif di 6/6 stream, tetapi kecil di held-out kecuali SUN. Pada compute sama, keunggulan ACC hampir hilang | C1 LAION dari A0 seed 1-3 (CPU). Peak VRAM dari metrics.json (CPU) | P0 |
| 6 | Pre-update vs post-update | TERBUKTI (kode); ablation BELUM | doco.py:182-190, 292, 428-431; run_sm8.py:143-150 | Sampel diterima: logit dihitung sebelum optimizer.step (pre-update). Sampel ditolak: `_infer_ood` setelah refine (post-update). Jalur ALL: semua diterima, jadi seluruh energi deteksi pre-update | Kode sesuai Pers. (3.22)-(3.25). Algoritma 1 perlu menuliskan aturan ini | Perbaiki Algoritma 1. Ablation all-pre / all-post butuh forward tambahan (GPU, prioritas rendah) | P1 |
| 7 | Routing sebagai sumber kegagalan | TERBUKTI SEBAGIAN | d11; d21; U1; SM10; UB-E2; D0 | Known ditolak 33.5%, ACC 38.5%, top-5 69.9% vs diterima 81.6% / 95.7% (d11, Places s1, konfigurasi lama K3-DOCO). PO_LR semua stream: presisi 58-83%, recall 61-79%. Oracle admission bersih: +0.63 ACC (U1). SM10 recall 0.655 -> 0.780: +0.12 ACC. UB-E2 (oracle CE, 1 domain blur): +1.4 H. Oracle best-arm: +1.06 H | Membersihkan admission (pada skema yang diuji) memberi ceiling kecil, sekitar +0.6 ACC. Celah besar ada pada kualitas prediksi known yang ditolak. Ini bukan batas universal | Tidak perlu eksperimen baru untuk sempro. Nyatakan asal dan protokol setiap angka | P1 |
| 8 | Kesalahan: variance atau bias sistematis | TERBUKTI | d21; d22; E6 (sistem DINO) | Both-wrong-same-label 69-74%. Oracle any-of-3 ~72% vs ensemble 67.5%. Top-10 kelas hanya 5.5-5.9% error (tanpa attractor). Debias marginal +0.03..+0.18. Near-miss: rank kelas benar median 1.2-1.4 | Kesalahan dominan adalah kebingungan bersama pada level sampel (bias), bukan variansi. Ensemble hanya memperbaiki sekitar 1 pp | Tidak perlu | P1 |
| 9 | Loss L_stat dan L_reg mendukung dua tujuan | BELUM TERBUKTI | doco.py:413-426; LOSS_CONFLICT.csv; ML / SS / SS10 | Kode: L_stat = norm L2 (tidak dikuadratkan, std unbiased); L_reg = Frobenius (tidak dikuadratkan); beta 0.5. Cosine gradien stat vs reg 0.65-0.998 (3 korupsi, batch pertama). Mengganti target L_stat: ML ACC -3.17 / AUROC +0.60; SS +0.53; SS10 dose-response gagal | Rumus = kode (perlu dicek terhadap Bab 3). Tidak ada ablation L_stat-only / L_reg-only untuk VRDD. Hubungan loss dengan kinerja tidak monoton | CPU: korelasi loss per batch (losses_adapt) dengan ACC. GPU opsional: beta = 0 pada jalur ALL (dev, 1 seed) | P1 |
| 10 | Negative transfer saat domain berganti | BELUM DIAUDIT (untuk PO_LR) | d11 (konfigurasi lama); log SM5 | Konfigurasi lama: tidak ada transien awal domain. PO_LR menang per domain 13/15, 10/15, 11/15. Seed 2: domain awal ~0, akhir +2.5..+5.2 | Rata-rata positif, tetapi efek transisi PO_LR belum diukur | CPU: ACC k batch pertama setelah pergantian, PO_LR vs A0, 3 seed x 6 stream | P1 |
| 11 | ACC dan AUROC naik bersamaan | TERBUKTI SEBAGIAN | conflict_diag per_domain.csv (VRDD-2x vs DOCO) | IN-C n = 270 (seed x stream x domain): keduanya naik 191 (71%), ACC naik AUROC turun 21, ACC turun AUROC naik 49, keduanya turun 9; H naik 246 (91%). Per seed dACC +0.97/+1.23/+1.33, dAUROC +2.40/+2.48/+2.77. SSB-Hard keduanya naik 21/45. LAION n = 108: keduanya naik 55 (51%), keduanya turun 23, H naik 69 (64%) | Rata-rata keduanya naik. Di dalam satu model trade-off tetap ada (ALL vs FILTERED); VRDD menghindarinya dengan dua model, tidak menyelesaikannya | Tidak perlu | P2 |
| 12 | Generalisasi | TERBUKTI SEBAGIAN | SM5-A2; PROTOCOL_LAION; d19; final_tables | Konfigurasi (PO_LR + PO_LR_ALL, lr x 6.5) dibekukan di Places sebelum held-out. Held-out IN-C 5 stream x 15 domain x 3 seed + LAION 36 domain. Urutan sampel: label diasersi sama antar-arm. Wilcoxon memperlakukan domain berurutan sebagai independen | Held-out bersih untuk hyperparameter. p-value optimistis karena dependensi domain. n seed = 3 | Laporkan statistik per seed dan per stream di samping p-value unit. Nyatakan VRDD-1x sebagai varian reduksi yang didefinisikan belakangan | P2 |
| 13 | Komponen mahal dengan kontribusi kecil | TERBUKTI SEBAGIAN | final_tables; K-curve Places; capacity_control | Optimizer persisten: 0 compute, +1.18 ACC. Jalur deteksi (+1x): dH +0.96 (IN-C), +0.44 (LAION). Prompt klasifikasi ke-2 dan ke-3: dH +0.35 dan +0.15 (Places). FIFO per jalur: tidak diablasi | VRDD-1x mempertahankan ACC penuh dan sekitar 43% (IN-C) / 83% (LAION) gain H dengan 1x compute | Tidak perlu eksperimen. Laporkan kurva compute-vs-H | P2 |
| 14 | Novelty di luar kombinasi baseline | TERBUKTI SEBAGIAN (empiris); literatur BELUM | Semua di atas | Persistensi optimizer adalah standar di TTA (Tent membuat optimizer sekali, perlu verifikasi); DOCO membuatnya ulang per batch. Energi = skor yang sudah dikenal. Ensemble = dikenal | Kontribusi terkuat yang terbukti: trade-off populasi update dan jalur deteksi ALL yang mengungguli dua prompt FILTERED. PO_LR adalah koreksi atas desain optimizer DOCO, bukan metode baru | Penelusuran literatur: UniEnt, LU-OSTTA, OSTTA dengan jalur terpisah; Tent / EATA optimizer state | P0 |

**Catatan C (kontras H setara compute, `capacity_control.py`, CPU, 3 seed):** per-domain H, lalu rata-rata.

| Kontras | IN-C (n = 90) | LAION-C (n = 36) |
|---|---|---|
| VRDD-2x - VRDD-1x (nilai jalur deteksi, +1x compute) | +0.97 (82/90, p 6e-12) | +0.44 (26/36, p 7e-3) |
| VRDD-2x - (PO_LR + A0), 2x | +0.27 (58/90, p 2e-3) | **-1.20** (13/36, p 0.02) |
| VRDD-2x - (PO_LR + PO_LR seed lain), 2x | +0.17 (49/90, p 0.10) | **-1.94** (3/36, p 3e-7) |

Pada compute 2x, jalur deteksi ALL **tidak** mengungguli ensemble dua prompt FILTERED dalam H: setara di IN-C dan kalah di
LAION-C. Keunggulan AUROC jalur ALL (+1.6..+2.7) dikalahkan oleh kenaikan ACC dari ensemble (+0.5..+1.9). Catatan: F2s
menggabungkan dua run dengan seed berbeda (dua run independen, dapat dideploy); F2 menggabungkan PO_LR dan DOCO.

## 1. Lima keraguan yang sudah terjawab (tidak perlu eksperimen ulang)
1. **(8) Sumber kesalahan:** dominan bias atau kebingungan bersama, bukan variansi (d21, d22).
2. **(6) Urutan pre/post-update di kode:** sesuai Pers. (3.22)-(3.25) (doco.py:428-431, 292). Yang perlu diperbaiki hanya Algoritma 1.
3. **(1) Kapasitas vs populasi:** untuk AUROC, 1 prompt ALL > 2 prompt FILTERED (IN-C dan LAION). Untuk H setara compute, sudah terjawab negatif (catatan C).
4. **(7) Ceiling perbaikan admission:** sekitar +0.6 ACC (U1 oracle, SM10). Tidak perlu eksperimen routing baru untuk sempro.
5. **(3, sebagian) Persistensi saja tidak cukup:** PO -0.24, PS_LR -1.27. Gain PO_LR spesifik pada AdamW dengan langkah terkalibrasi.

## 2. Lima keraguan paling berbahaya yang masih terbuka (urut risiko)
1. **Nilai pemisahan jalur di level H.** Sudah terjawab negatif pada 2x compute (catatan C). Yang masih terbuka: apakah sistem 3x (ensemble FILTERED + jalur ALL) mengungguli ensemble FILTERED 3 prompt. Tanpa ini, pemisahan hanya bisa diklaim untuk AUROC.
2. **Klaim "Variance-Reduced" (4).** Tidak ada pengukuran variansi update untuk K = 1, dan diversitas ensemble hanya 3%. Nama metode bisa diserang langsung.
3. **Novelty PO_LR (14).** Optimizer persisten adalah praktik standar TTA. Kontribusinya adalah kalibrasi langkah untuk mempertahankan ukuran langkah DOCO; ini harus dibingkai jujur.
4. **Mekanisme ALL (2).** Belum dieliminasi bahwa efeknya sebagian adalah perubahan skala logit. Near-OOD tidak membaik.
5. **Keunggulan setara compute di held-out (5)** kecil (Textures +0.09, SSB +0.08 H), dan C1 untuk LAION belum ada.

## 3. Kontribusi VRDD terkuat secara empiris
- **PO_LR pada 1x compute (paling kuat):** +1.18 ACC (IN-C, 6/6 stream, 3 seed) dan +2.38 ACC (LAION), dengan kontrol negatif PO dan PS_LR; VRDD-1x dH +0.72 (IN-C) / +2.21 (LAION) tanpa tambahan compute.
- **Trade-off populasi update** sebagai temuan: ALL menaikkan AUROC dan menurunkan ACC di DOCO dan PO_LR, 3 seed, 2 benchmark. Jalur deteksi ALL mengungguli dua prompt FILTERED untuk AUROC, **tetapi tidak untuk H pada compute sama**.

## 4. Klaim proposal yang perlu diperlemah, dipertajam, atau diganti
- "Mengurangi konflik adaptasi" diganti menjadi "menghindari trade-off populasi update dengan dua jalur". Tidak ada konflik gradien antar-objektif karena loss sama.
- "Variance-Reduced" diganti atau diberi catatan. Untuk K = 1 yang terukur adalah kenaikan ACC; reduksi variansi adalah hipotesis mekanisme. Untuk ensemble, diversitas yang terukur kecil (3%).
- "VRDD mengatasi trade-off" diperlemah menjadi "rata-rata ACC dan AUROC naik bersamaan pada 71% kondisi IN-C (51% LAION) dengan biaya 2x".
- "Erosi deteksi seiring waktu" **tidak boleh** diklaim (CONFLICT_DIAG D2: gap datar / mengecil).
- Klaim near-OOD harus eksplisit negatif atau netral (SSB-Hard).
- Kalimat tentang routing tidak boleh memakai +1.4 H sebagai batas universal.

## 5. Eksperimen minimum yang belum ada
CPU, dari output lama:
1. Sistem 3x: ensemble 2 PO_LR (prediksi + energi FILTERED) + jalur ALL, dibandingkan ensemble 3 PO_LR.
2. C1 untuk LAION (ensemble A0 seed 1-3).
3. Kontrol skala skor deteksi: MSP, max-logit, suhu, norma logit.
4. Analisis transisi domain PO_LR vs A0.
5. Korelasi loss per batch dengan ACC.
6. Distribusi norma langkah PO_LR vs A0 dari log.

GPU, hanya jika penguji menuntut (dev Places, seed 1):
7. Logging vektor update untuk mengukur Pers. (3.27).
8. Ablation beta = 0 pada jalur ALL.
9. Inferensi all-pre / all-post.

## 6. Kelayakan untuk sempro
Layak dipertahankan dengan pembingkaian ulang. Batas klaim yang aman:
- (a) Pada OCTTA berbasis DOCO, populasi update yang optimal untuk klasifikasi dan deteksi berbeda (bukti kuat).
- (b) Jalur deteksi yang beradaptasi pada semua sampel meningkatkan AUROC lebih dari tambahan prompt FILTERED (bukti kuat), tetapi pada compute sama tidak memberi H lebih tinggi daripada ensemble FILTERED (catatan C). Pemisahan jalur hanya boleh diklaim sebagai cara memperoleh AUROC, bukan sebagai sumber keunggulan H.
- (c) Optimizer AdamW persisten dengan kalibrasi langkah menaikkan ACC pada 1x compute (bukti kuat, tetapi novelty terbatas).
- (d) Keunggulan atas ensemble DOCO setara compute positif tetapi kecil di held-out.
- (e) Tidak ada perbaikan near-OOD.
- Hindari klaim mekanisme variansi dan klaim erosi temporal.
