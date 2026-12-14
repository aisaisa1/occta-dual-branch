# Audit: DOCO+P1 closed-set 38,43 (lokal) vs 43,1 (makalah DOCO, Tabel 3)

14 Des 2026. Tidak ada run baru. Sumber: makalah DOCO (arXiv 2604.21772, Tabel 3); `TABLES_PART3_5080.json` (3 seed);
`part3_runs/*/SOURCE_MANIFEST.json`, `CLOSED_REPORT.txt`, log native PART 18 (source) dan PART 10 (DOCO) di disk 5080.

## 1. Set benchmark sama, dan selisihnya terpusat di IN-Sketch dan IN-R

| | IN-C | IN-A | IN-R | IN-Sketch | IN-L | rata-rata |
|---|---|---|---|---|---|---|
| DOCO, makalah | 60,6 | 31,7 | 47,4 | 49,5 | 26,3 | 43,1 |
| DOCO+P1, lokal | 65,00 | 40,03 | 35,24 | 27,60 | 24,28 | 38,43 |
| selisih | +4,40 | +8,33 | −12,16 | −21,90 | −2,02 | −4,67 |
| sumbangan ke selisih rata-rata | +0,88 | +1,67 | −2,43 | **−4,38** | −0,40 | −4,67 |
| Source, makalah | 49,8 | 28,1 | 43,6 | 46,6 | 16,2 | 36,9 |
| Source, lokal (P1) | 55,16 | 39,90 | 33,96 | 26,28 | 6,55 | 32,37 |
| selisih Source | +5,4 | +11,8 | −9,6 | −20,3 | −9,7 | −4,5 |

Model **Source tanpa adaptasi** sudah berbeda dengan pola yang sama (−4,5 dari −4,67). Jadi penyebab utamanya ada sebelum
adaptasi (pra-pemrosesan, checkpoint, atau data), bukan implementasi DOCO dan bukan seed.

## 2. Kandidat penyebab

| kandidat | bukti yang ada | status |
|---|---|---|
| Set benchmark berbeda | lima kolom sama | disingkirkan |
| Normalisasi P1, IN-C | Source native 51,36 → P1 55,13; DOCO native 63,85 → P1 65,02 (stream OCTTA) | menaikkan angka lokal; arah berlawanan dengan gap |
| Normalisasi P1, IN-L | Source native 6,76, P1 6,55; makalah 16,2 | **bukan** penyebab di IN-L |
| Normalisasi P1, IN-A/R/Sketch | tidak ada run Source native lokal | belum diuji |
| Geometri citra, IN-A/R/Sketch | kode rilis memakai `CenterCrop(224)` **tanpa Resize** (`octta_data.py:_build_eval_transform`; komentarnya menyebut gambar "already 224x224", yang benar untuk IN-C/IN-L tetapi tidak untuk IN-A/R/Sketch). Sampel 400 gambar per set: sisi pendek median 375 / 375 / 540 px; crop 224 hanya memuat median 27 % / 27 % / 14 % luas gambar | **hipotesis terkuat**: kehilangan terbesar ada di set dengan crop paling sempit (Sketch) |
| Data atau intensitas IN-L | Source native lokal 6,76 vs 16,2 dengan kode rilis yang sama, intensity 3 | terbuka; perlu dicocokkan dengan berkas rilis Hugging Face |
| Checkpoint timm | makalah tidak menyebut tag; Source native IN-C 51,36 vs 49,8 | terbuka |
| Protokol (jumlah sampel, seed, mask kelas) | makalah tidak menyebutkannya; lokal mengikuti kode rilis (5.000 gambar, argmax 1.000 kelas) | tidak dapat diputuskan dari makalah |

Kesimpulan: gap **bukan** karena set benchmark dan, sejauh yang dapat diuji dari data yang ada, bukan karena P1. Geometri crop adalah
penjelasan yang paling cocok dengan pola R dan Sketch, tetapi **belum dibuktikan**. IN-L punya penyebab terpisah.

## 3. Akibat untuk naskah

- 43,1 dan 38,43 tidak sebanding; jangan ditaruh di satu kolom tanpa catatan. `paper_icip/tab_main_combined.tex` sekarang melakukannya
  (kolom "Closed, Avg. ACC").
- Perbandingan antarsistem lokal tetap sah: semua memakai daftar sampel dan protokol yang sama. Yang perlu diungkap: pada IN-A/R/Sketch
  ViT melihat crop 224 tanpa resize, dan DINOv2 memakai transformnya sendiri.

## 4. Run yang bisa memutuskan (BELUM dijalankan; estimasi, bukan pengukuran)

Dasar: Source lokal sekitar 9 s per 5.000 gambar; domain closed DOCO sekitar 1 menit.

| run | isi | estimasi GPU |
|---|---|---|
| R1 | Source, IN-A/R/Sketch × {CenterCrop, Resize 256 + CenterCrop} × {tanpa norm, P1}; 12 sel, 3 sudah ada | ~5 menit |
| R2 | Source, IN-L pada intensitas lain yang tersedia + cek checksum terhadap rilis HF (CPU/unduh) | ~5 menit + unduhan |
| R3 | hanya kalau R1 menjelaskan gap: DOCO+P1, F, dan logit DINOv2 pada transform baru, 3 dataset × 3 seed | ~0,5–1 jam |

R1 cukup untuk menguji hipotesis geometri. R3 akan mengubah protokol closed-set, jadi butuh amandemen dan keputusan peneliti.

## 5. R1: aturan yang ditulis sebelum run (14 Des 2026, diizinkan peneliti)

Diagnostik, tanpa adaptasi, tanpa pemilihan parameter. Source ViT-B/16 (checkpoint yang dipin), daftar sampel seed 1 Bagian 3
(5.000 gambar per set, batch 64), IN-A / IN-R / IN-Sketch × {CenterCrop 224; Resize 256 bilinear + CenterCrop 224} × {tanpa norm; Normalize(0,5, 0,5)}.
- Gate: sel CenterCrop + norm P1 mereproduksi 39,90 / 33,96 / 26,28 (|Δ| ≤ 0,05).
- **Hipotesis geometri didukung** kalau Resize, pada salah satu pilihan normalisasi yang sama untuk ketiga set, membuat Source lokal berjarak ≤ 3 poin dari
  makalah (28,1 / 43,6 / 46,6) di **ketiga** set. **Didukung sebagian** kalau Resize memperkecil |jarak| di ketiga set tetapi tidak semuanya ≤ 3 poin.
  Selain itu: tidak didukung.
- Hasil R1 tidak mengubah tabel mana pun. Perubahan protokol closed-set (R3) butuh amandemen dan keputusan peneliti.

## 6. Hasil R1: hipotesis geometri **didukung**

Gate PASS (selisih 0,00 di ketiga set). Waktu 102 s. Sumber: `closed_r1.json`, kode commit `09b8135`.

| Source, ACC (%) | IN-A | IN-R | IN-Sketch |
|---|---|---|---|
| Makalah | 28,1 | 43,6 | 46,6 |
| CenterCrop, tanpa norm (kode rilis) | 37,96 | 34,34 | 26,40 |
| CenterCrop, P1 (protokol lokal) | 39,90 | 33,96 | 26,28 |
| **Resize 256 + CenterCrop, tanpa norm** | **28,64** | **42,48** | **45,98** |
| Resize 256 + CenterCrop, P1 | 31,08 | 42,04 | 45,58 |

- Dengan Resize, Source lokal berjarak ≤ 1,2 poin dari makalah tanpa norm, dan ≤ 3,0 poin dengan P1. Angka makalah konsisten dengan
  Resize 256 + CenterCrop tanpa normalisasi, sedangkan kode rilis hanya melakukan CenterCrop.
- Normalisasi P1 hanya menggeser 0,1–2,4 poin di ketiga set ini; bukan penyebab utama.
- Rata-rata 5 set Source lokal dengan Resize + P1 menjadi 36,1 (IN-C 55,16 dan IN-L 6,55 tetap), makalah 36,9.
- Belum terjelaskan: IN-L (Source 6,55 vs 16,2). R1 hanya menguji Source; angka DOCO dan PACE dengan Resize belum diukur (R3).

## 7. R3 disetujui peneliti (14 Des 2026)

Protokol, gate, dan aturan pelaporan ditulis sebelum run: `experiment_config.yaml`, `amendment_A20_closed_resize`. Logit DINOv2 tidak
diulang karena transform resminya sudah memakai Resize 256 (§4 memperkirakan perlu diulang; itu keliru).

## 8. Hasil R3 (14 Des 2026)

Gate G0-G3 PASS. 18/18 run (DOCO+P1 dan F, 3 set × 3 seed) COMPLETE, 0 gagal; GPU 41 menit (09:22-10:03, termasuk gate dan jeda). Tabel lengkap: `CLOSED_R3.md`.

| ACC (%), 3 seed | IN-C | IN-A | IN-R | IN-Sketch | IN-L | rata-rata |
|---|---|---|---|---|---|---|
| DOCO, makalah | 60,6 | 31,7 | 47,4 | 49,5 | 26,3 | 43,1 |
| DOCO+P1, Resize (R3) | 65,00 | 30,85 | 44,13 | 48,75 | 24,28 | **42,60** |
| DOCO+P1, lama | 65,00 | 40,03 | 35,24 | 27,60 | 24,28 | 38,43 |
| DINOv2-L beku | 62,23 | 52,20 | 57,02 | 59,24 | 18,70 | 49,88 |
| DOCO+DINOv2, Resize | 70,22 | 47,44 | 54,70 | 58,89 | 26,92 | 51,63 |
| PACE, Resize | 70,33 | 47,91 | 57,09 | 59,45 | 28,28 | **52,61** (lama 52,69) |

- Gap rata-rata DOCO ke makalah turun dari −4,67 ke −0,50. Rata-rata yang dekat ini menutupi selisih berlawanan tanda: IN-C +4,40, IN-R −3,27, IN-L −2,02.
- Selisih PACE − DOCO+P1 rata-rata turun dari +14,26 ke +10,01, karena baseline naik dan PACE hampir tetap.
- PACE − DOCO+DINOv2: +0,98 (per seed +1,09 / +0,76 / +1,09), lebih tinggi di kelima kolom. Sebelumnya +1,18.
- **Negatif:** di IN-A, PACE tetap di bawah DINOv2-L (−4,29) dan lebih rendah dari angka lamanya; F dan F+K2 sedikit di bawah DOCO+P1 (−0,19 dan −0,09).
  Di IN-R dan IN-Sketch, PACE setara DINOv2-L (+0,07 dan +0,21; seed IN-R −0,12 / +0,14 / +0,20), bukan unggul jelas.
- Teks naskah yang terdampak: `paper_icip/tab_main_combined.tex` (kolom closed), `paper_icip/sec_experiments_id.tex` (paragraf closed-set; kalimat "DINOv2-L
  melampaui PACE di ketiga benchmark" kini hanya benar untuk IN-A), `paper_tables/TABLES_PACE_5080_paper.tex` (tab:closed). Belum diubah.
