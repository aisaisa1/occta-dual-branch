# Temuan Mekanisme Cabang Deteksi VRDD (diagnostik d26–d32)

Ringkasan untuk seminar proposal. Semua analisis dijalankan di CPU dengan output per sampel yang sudah ada (RTX 3060),
backbone ViT-B/16, ImageNet-C sev 5, 15 domain kontinu, seed 1–3. Tidak ada label yang dipakai di dalam metode; label hanya
untuk evaluasi. Kode dan hasil: `research_integration/strong_method/diag/d26_*.py` s.d. `d32_*.py`, log di
`strong_method/RESEARCH_LOG.md`.

Notasi: **FILTERED** = cabang klasifikasi VRDD (PO_LR, adaptasi hanya pada sampel yang lolos routing DOCO);
**ALL** = cabang deteksi VRDD (PO_LR_ALL, adaptasi pada semua sampel); **VRDD** = ACC dari FILTERED + skor energi dari ALL.
Fitur CLS dipulihkan eksak dari logit (W rank penuh; galat 1,4e-3 dari penyimpanan fp16) dan dipecah menjadi magnitude
r = ‖f‖ dan arah u = f/‖f‖.

## 1. Pertanyaan

Mengapa cabang deteksi yang diadaptasi pada semua sampel menaikkan AUROC, sedangkan cabang yang difilter menjaga ACC?
Apakah keuntungan itu perlu dibayar dengan cabang adaptasi kedua?

## 2. Temuan yang stabil (3 seed, mayoritas stream)

| # | Temuan | Bukti |
|---|---|---|
| T1 | **ACC dibawa oleh arah fitur.** Menukar magnitude antar-cabang tidak mengubah ACC. | ΔACC ≤ 0,01 pp di 18/18 sel (seed × stream); 25–46 dari 74.880 prediksi berubah. Matematis: argmax(rWu + b) = argmax(Wu + b/r), \|b\| ≤ 0,035 vs margin median 1,33. |
| T2 | **Di model awal, norma fitur unknown lebih besar daripada known di bawah korupsi.** | Source (Places365): norma known 35,2 vs unknown 38,9; AUROC norma saja 31,4. |
| T3 | **Adaptasi pada semua sampel menekan norma unknown secara selektif.** | Rasio norma ALL/FILTERED: known 0,96–1,21, unknown 0,58–0,94; unknown < known di 18/18 sel. |
| T4 | **ALL menaikkan AUROC energi pada far-OOD.** | Positif di 15/15 sel (Places, Textures, iNat, SUN, NINCO); SSB-Hard hanya 1/3. |
| T5 | **Arah FILTERED + magnitude ALL sudah cukup untuk AUROC setara ALL tanpa kehilangan ACC** (komposisi oracle). | Dalam 0,5 AUROC dari ALL di Places, Textures, iNat, SUN (12/12); gagal di NINCO (−0,8 s.d. −1,1) dan SSB-Hard (−1,9 s.d. −2,3). |

Mekanisme yang didukung data: DOCO mencocokkan mean/std fitur batch ke statistik source. Pada cabang ALL, unknown ikut
dihitung, sehingga norma unknown yang membengkak ditekan; pada cabang FILTERED unknown tidak ikut, sehingga koreksinya
hanya parsial. Inilah alasan klasifikasi dan deteksi membutuhkan populasi adaptasi yang berbeda.

## 3. Temuan yang bergantung pada stream

- **Dominasi magnitude hanya di Places365.** Jika magnitude dihapus, gain AUROC Places turun dari +5,2…+6,7 menjadi
  +0,7…+1,6 (3/3 seed). Di iNat dan SUN gain tanpa magnitude justru lebih besar dari gain energi: arah fitur ikut
  berperan besar. Penghapusan magnitude bukan dekomposisi aditif, jadi tidak dipakai sebagai bukti kausal.
- **Near-OOD (SSB-Hard) tidak tersentuh mekanisme ini.** Norma tidak informatif (AUROC norma ~44 → ~49) dan ALL tidak
  menaikkan AUROC.

## 4. Apakah cabang kedua perlu? Pembanding tanpa biaya (K2)

**K2** = kalibrasi tanpa training pada output cabang FILTERED: tiap batch, fitur distandardisasi dengan EMA kausal
(momentum 0,9) mean/std batch lalu dipetakan ke statistik source DOCO. Biaya ≈ 0.

| Stream | H FILTERED | H FILTERED+K2 | H VRDD | H VRDD+K2 | VRDD+K2 − FILTERED+K2 |
|---|---|---|---|---|---|
| Places365 (dev) | 72,78 | 73,73 | 75,18 | 75,28 | +1,55 |
| Textures | 74,36 | 75,07 | 75,44 | 75,52 | +0,45 |
| iNaturalist | 78,73 | 78,92 | 79,18 | 79,21 | +0,29 |
| SUN | 77,05 | 77,64 | 78,25 | 78,29 | +0,65 |
| NINCO | 72,13 | 72,88 | 73,11 | 73,40 | +0,52 |
| SSB-Hard | 66,61 | **67,60** | 66,30 | 66,97 | −0,63 |

(rata-rata 3 seed; biaya: VRDD ≈ 2,1× DOCO, FILTERED+K2 ≈ 1,0×)

- K2 saja menaikkan H +0,2 s.d. +1,0 di semua stream, termasuk SSB-Hard, dan sudah mengambil 39–78% keuntungan VRDD.
- Cabang kedua menambah +0,3 s.d. +0,65 H di stream test far-OOD (konsisten: 31–44 dari 45 domain×seed naik),
  tetapi merugikan near-OOD.
- K2 memulihkan 32–75% gain AUROC cabang ALL; sisanya memang membutuhkan adaptasi di dalam jaringan. Menyamakan statistik
  norma saja justru merugikan, karena yang penting adalah penekanan **selektif** pada unknown.

## 5. Bisakah memilih kapan cabang ALL dipakai tanpa label?

Dari enam statistik tanpa label, hanya **bimodalitas energi** (Ashman D cabang ALL dikurangi K2) yang konsisten
(korelasi dev 0,80, held-out 0,55). Seleksi per domain dengan ambang dari Places365 menaikkan H held-out hanya +0,12
dibanding selalu memakai VRDD, tidak mengenali SSB-Hard (korelasi 0,00), dan baru bisa dihitung setelah cabang ALL
dijalankan, sehingga tidak menghemat biaya.

## 6. Implikasi untuk metode yang diusulkan

1. Konflik klasifikasi–deteksi punya penjelasan mekanistik: **ACC ditentukan arah fitur, AUROC sangat dipengaruhi
   magnitude unknown**, dan keduanya menuntut populasi adaptasi yang berbeda.
2. **FILTERED+K2** adalah varian efisien (≈ 1× biaya DOCO) yang konsisten lebih baik dari DOCO dan cabang FILTERED.
3. **VRDD+K2** adalah varian berbiaya tinggi (≈ 2×) dengan tambahan +0,3 s.d. +0,65 H di far-OOD; tidak disarankan untuk
   near-OOD.
4. Literatur terdekat yang wajib dibahas: ROSETTA (arXiv 2604.01589) juga menekan norma fitur sampel OOD, tetapi
   membutuhkan detektor; di sini penekanan terjadi lewat pencocokan statistik seluruh batch.

## 7. Batasan

- Semua angka dari mesin 3060 dan backbone ViT-B; belum diuji di LAION-C, closed-set, maupun backbone lain.
- Bentuk K2 ditetapkan sebelum diuji dan tidak di-tune, tetapi idenya lahir dari analisis data dev yang sama.
- Hipotesis "satu prompt + loss norma" belum diuji (butuh run GPU); analisis K4 menunjukkan loss norma skalar saja
  kemungkinan kontraproduktif.
- Near-OOD (SSB-Hard) tetap belum terpecahkan oleh semua varian.
