# Closed-set R3: IN-A / IN-R / IN-Sketch dengan Resize 256 + CenterCrop 224 + P1

Amandemen `amendment_A20_closed_resize`. Hanya transform target ViT yang berubah; daftar sampel, harness, K2, fusi, dan logit DINOv2 sama dengan Bagian 3. IN-C dan IN-L memakai run lama. Tabel lama: `TABLES_PART3_5080.md`.

**G3 (sel IN-C, IN-L, dan DINOv2-L tidak berubah):** 18 sel, max |selisih| = 0.0000 -> PASS

## Kalimat kutipan untuk naskah: protokol gambar

> **ID:** Untuk ImageNet-A, -R, dan -Sketch, sisi terpendek setiap gambar diubah menjadi 256 piksel (rasio aspek dipertahankan, interpolasi bilinear), lalu dipotong di tengah menjadi 224×224; langkah resize ini tidak ada dalam kode resmi DOCO, yang langsung melakukan center crop 224×224 pada gambar beresolusi asli.

> **EN:** For ImageNet-A, -R, and -Sketch, the shorter side of each image is resized to 256 pixels (aspect ratio preserved, bilinear interpolation) and the result is center-cropped to 224×224; this resize step is not part of the official DOCO code, which center-crops the original-resolution images to 224×224 directly.

Rincian: ViT memakai `Resize(256)` + `CenterCrop(224)` + `ToTensor` + `Normalize(0.5, 0.5)` (P1); normalisasi P1 juga tidak ada dalam kode resmi. Kode resmi: `imagenet/octta_data_closed.py`
(ketiga loader memanggil `octta_data._build_eval_transform` = `CenterCrop(224)` + `ToTensor`). DINOv2-L memakai transform resminya sendiri (Resize 256 bikubik,
CenterCrop 224, normalisasi ImageNet). Makalah DOCO tidak dapat dipakai sebagai bukti bahwa mereka memakai resize: R1 hanya menunjukkan bahwa angka Source mereka konsisten dengan resize.

## Perubahan per sel: baru (lama)

| Method | IN-C | IN-A | IN-R | IN-Sketch | IN-L | avg |
|---|---|---|---|---|---|---|
| DOCO+P1 | 65.00 (65.00) | 30.85 (40.03) | 44.13 (35.24) | 48.75 (27.60) | 24.28 (24.28) | 42.60 (38.43) |
| DINOv2-L | 62.23 (62.23) | 52.20 (52.20) | 57.02 (57.02) | 59.24 (59.24) | 18.70 (18.70) | 49.88 (49.88) |
| F | 65.58 (65.58) | 30.66 (40.14) | 45.20 (36.08) | 49.19 (28.49) | 26.52 (26.52) | 43.43 (39.36) |
| F+K2 | 65.73 (65.73) | 30.76 (40.21) | 45.91 (36.71) | 49.73 (28.89) | 26.69 (26.69) | 43.76 (39.65) |
| DOCO+DINOv2 | 70.22 (70.22) | 47.44 (51.37) | 54.70 (53.51) | 58.89 (55.55) | 26.92 (26.92) | 51.63 (51.51) |
| F+DINOv2 | 70.28 (70.28) | 47.40 (51.25) | 55.77 (54.70) | 58.97 (56.36) | 28.16 (28.16) | 52.11 (52.15) |
| F+K2+DINOv2 (PACE) | 70.33 (70.33) | 47.91 (51.67) | 57.09 (55.89) | 59.45 (57.31) | 28.28 (28.28) | 52.61 (52.69) |

## Jarak ke makalah DOCO (Tabel 3 makalah; deskriptif, makalah tidak memakai P1)

| | IN-C | IN-A | IN-R | IN-Sketch | IN-L |
|---|---|---|---|---|---|
| DOCO makalah | 60.6 | 31.7 | 47.4 | 49.5 | 26.3 |
| DOCO+P1 baru − makalah | +4.40 | -0.85 | -3.27 | -0.75 | -2.02 |
| DOCO+P1 lama − makalah | +4.40 | +8.33 | -12.16 | -21.90 | -2.02 |

---

Keluaran `tables_part3.main` pada root R3:

# Bagian 3: Tabel 3 closed-set lengkap (RTX 5080, seed 1–3)

Dihasilkan oleh research_integration/port_5080/tables_part3.py (mengimpor tables_part2.py). Semua angka dari satu mesin. Sel = rata-rata domain per seed, lalu rata-rata 3 seed (std antar-seed di JSON). Avg. = rata-rata lima kolom. Di closed-set TRIADE = F (cabang deteksi tidak dipakai). **Tebal** = terbaik, <u>garis bawah</u> = kedua.

## Table 3. Accuracy (%) under the closed-set setting

| Method | IN-C | IN-A | IN-R | IN-Sketch | IN-L | Avg. |
|---|---|---|---|---|---|---|
| DOCO+P1 | 65.00 | 30.85 | 44.13 | 48.75 | 24.28 | 42.60 |
| DINOv2-L | 62.23 | **52.20** | <u>57.02</u> | <u>59.24</u> | 18.70 | 49.88 |
| F | 65.58 | 30.66 | 45.20 | 49.19 | 26.52 | 43.43 |
| F+K2 | 65.73 | 30.76 | 45.91 | 49.73 | 26.69 | 43.76 |
| DOCO+DINOv2 | 70.22 | 47.44 | 54.70 | 58.89 | 26.92 | 51.63 |
| F+DINOv2 | <u>70.28</u> | 47.40 | 55.77 | 58.97 | <u>28.16</u> | <u>52.11</u> |
| F+K2+DINOv2 (PACE) | **70.33** | <u>47.91</u> | **57.09** | **59.45** | **28.28** | **52.61** |

Domain per kolom: IN-C 15 korupsi (severity 5, 9.984 sampel/domain, Bagian 1); IN-A, IN-R, IN-Sketch 1 domain × 5.000 (79 batch, batch terakhir 8; amandemen P3A-1); IN-L 6 korupsi LAION-C intensity 3 × 4.992 (78 batch, drop_last native).

**Gate 4 (parity IN-C vs TABLES_PART2_5080.json):** 7 sel, max |selisih| = 0.0000 -> PASS

## Sanity (hanya dilaporkan)

DOCO+P1 vs Source (seed 1, rata-rata domain):

| Kolom | Source ACC | DOCO+P1 ACC | Δ |
|---|---|---|---|
| IN-A | 31.08 | 30.88 | -0.20 |
| IN-R | 42.04 | 43.32 | +1.28 |
| IN-Sketch | 45.58 | 48.42 | +2.84 |
| IN-L | 6.55 | 21.85 | +15.30 |

Uji berpasangan per kolom (unit = seed × domain; p Wilcoxon hanya deskriptif, unit sedikit):

| Kolom | Perbandingan | ΔACC | menang | n | p |
|---|---|---|---|---|---|
| IN-C | PACE − DOCO+DINOv2 | +0.11 | 29/45 | 45 | 0.088 |
| IN-C | PACE − DOCO+P1 | +5.33 | 42/45 | 45 | 1.6e-08 |
| IN-A | PACE − DOCO+DINOv2 | +0.47 | 3/3 | 3 | 0.25 |
| IN-A | PACE − DOCO+P1 | +17.07 | 3/3 | 3 | 0.25 |
| IN-R | PACE − DOCO+DINOv2 | +2.39 | 3/3 | 3 | 0.25 |
| IN-R | PACE − DOCO+P1 | +12.97 | 3/3 | 3 | 0.25 |
| IN-Sketch | PACE − DOCO+DINOv2 | +0.56 | 3/3 | 3 | 0.25 |
| IN-Sketch | PACE − DOCO+P1 | +10.70 | 3/3 | 3 | 0.25 |
| IN-L | PACE − DOCO+DINOv2 | +1.36 | 16/18 | 18 | 0.0014 |
| IN-L | PACE − DOCO+P1 | +4.00 | 9/18 | 18 | 0.39 |
