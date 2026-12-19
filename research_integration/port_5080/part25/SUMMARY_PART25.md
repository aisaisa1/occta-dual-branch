# SUMMARY PART 25: reference kalibrasi khusus peran untuk cabang A

**Keputusan: NO-GO.** P1 dan P2 gagal. Memilih sampel mirip-unknown dengan energi tidak memperbaiki TRIADE-FCS secara keseluruhan: ada gain di far OOD, tetapi rugi di near OOD.

- Prereg: commit `1a0b6ac`. Pemilihan dev: commit `ec71bc9`, sebelum angka test. Amandemen: tidak ada.
- Data test: 33 unit (stream × seed), 11 klaster. CPU replay, tanpa GPU.
- Sweep rasio lengkap (825 job; dilanjutkan setelah pemadaman listrik 19 Des 2026, job yang sudah selesai tidak dihitung ulang). Keputusan tidak bergantung pada sweep.

## Arm × metrik di test

| Arm | IN-C ACC / AUROC / H | LAION-C int 3 ACC / AUROC / H | LAION-C int 1 (held-out) ACC / AUROC / H |
|---|---|---|---|
| A0 full batch (TRIADE-FCS) | 71,13 / 89,20 / 78,93 | 28,91 / 66,71 / 36,98 | 73,46 / 89,37 / 80,44 |
| A1 energi, 25% | 71,13 / 88,18 / 78,42 | 28,91 / 66,94 / 36,93 | 73,46 / 89,32 / 80,31 |
| A2 energi 50% + reservoir 256 | 71,13 / 89,32 / 78,92 | 28,91 / 66,80 / 36,98 | 73,46 / 89,93 / 80,60 |
| A3 full batch + reservoir 256 | 71,13 / 88,95 / 78,79 | 28,91 / 67,05 / 37,02 | 73,46 / 89,21 / 80,32 |
| A4 acak 25% | 71,13 / 86,57 / 77,84 | 28,91 / 63,63 / 36,40 | 73,46 / 85,92 / 78,98 |
| A5 oracle unknown (`diagnostic`) | 71,13 / 93,17 / 80,49 | 28,91 / 72,21 / 38,03 | 73,46 / 93,55 / 82,09 |
| A6 oracle known (`diagnostic`) | 71,13 / 74,30 / 71,85 | 28,91 / 53,85 / 33,87 | 73,46 / 71,82 / 71,83 |

## Uji dan gate

| ID | Hasil | Angka |
|---|---|---|
| P1: ΔH(A1 − A0) | **FAIL** | −0,262 [−0,793, +0,183], p Holm 0,89 |
| P2: ΔH(A2 − A0) | **FAIL** | −0,009 [−0,285, +0,242], p Holm 0,98 |
| P3: ΔH(A2 − A3) | **FAIL** | +0,038 [−0,056, +0,126], p Holm 0,89 |
| R0 | PASS | identik bitwise, 441 domain |
| G1 (dev) | **HARD FAIL** | A1 menutup 0,23 dari gap AUROC ke A5 (syarat 0,50) |
| G2: ΔH(A1 − A4) | PASS | +0,550 [+0,191, +0,869] |
| G3 | **HARD FAIL** | A2 turun lebih dari 0,30 H di 5 stream near; terburuk −1,28 (int 1 ssb_hard). A1 terburuk −2,51, dan gagal juga di tingkat benchmark (IN-C −0,51) |
| G4 | PASS | selisih ACC maksimum 0,0 |
| G-id, G-label | PASS | 0,0; skor identik saat label dipermutasi |

Klaim yang tidak boleh dibuat: "estimator menutup gap oracle" (G1) dan klaim keamanan (G3). Klaim "seleksi energi lebih baik dari seleksi acak" didukung G2.

## Yang dipelajari (deskriptif)

| Kontras | Near: ΔAUROC / ΔH | Far: ΔAUROC / ΔH |
|---|---|---|
| A1 − A0 | −3,11 / −1,22 (H menang 0 dari 12 unit) | +1,25 / +0,29 (19 dari 21) |
| A2 − A0 | −1,55 / −0,55 (0 dari 12) | +1,04 / +0,30 (21 dari 21) |
| A5 − A0 (oracle) | +6,20 / +1,89 (12 dari 12) | +4,01 / +0,93 (21 dari 21) |

- **Headroom masih ada:** A5 − A0 = +4,81 AUROC [+3,66, +5,83] dan +1,28 H [+0,88, +1,76], 33 dari 33 unit.
- Oracle memberi gain terbesar justru di near OOD, tempat seleksi energi gagal. Ini cocok dengan penjelasan bahwa energi tidak memisahkan unknown near dari known, tetapi penyebabnya tidak diuji langsung.
- A6 (reference known) menjatuhkan AUROC 13,8 poin, jadi komposisi reference memang menentukan.
- Skor cabang A sendiri turun di A1 (AUROC_A −2,28 [−4,02, −0,78]).

## S1: fraksi unknown (replay-ratio, tanpa klaim konfirmatori)
Lengkap: 825 dari 825 job, 33 unit, 11 klaster. Tabel = ΔH terhadap A0 dengan CI 95%.

| r | A1 | A2 | A3 | A5 (oracle) |
|---|---|---|---|---|
| 0,10 | +0,02 [−0,26, +0,29] | +0,13 [−0,08, +0,34] | −0,07 [−0,32, +0,17] | +0,20 [+0,00, +0,41] |
| 0,25 | +0,00 [−0,41, +0,35] | +0,08 [−0,14, +0,28] | −0,06 [−0,29, +0,15] | +2,53 [+1,61, +3,63] |
| 0,50 | −0,25 [−0,77, +0,19] | −0,00 [−0,28, +0,25] | −0,06 [−0,32, +0,15] | +1,32 [+0,90, +1,82] |
| 0,75 | −0,40 [−0,98, +0,08] | −0,10 [−0,41, +0,18] | +0,04 [−0,14, +0,21] | +0,94 [+0,68, +1,25] |
| 0,90 | −0,54 [−1,17, −0,01] | −0,22 [−0,55, +0,10] | +0,05 [−0,12, +0,22] | +0,72 [+0,54, +0,92] |

- **S1 tidak terpenuhi:** gain A2 di r 0,10 dikurangi gain di r 0,50 = +0,132 [−0,006, +0,263], p 0,061, 25 dari 33 unit. Arahnya sesuai hipotesis, tetapi CI menyentuh nol.
- Gain A2 turun terus saat r naik, tetapi tidak ada satu r pun yang CI-nya di atas nol.
- A1 merugikan di r 0,90.
- Oracle di r 0,10 hampir tanpa gain karena subset unknown rata-rata hanya 3,5 sampel per batch, di bawah minimum 8, sehingga state **tidak pernah** di-update setelah inisialisasi (aturan populasi). Angka itu tidak mengukur headroom yang sebenarnya.

## Biaya
Waktu CPU cabang A per domain relatif terhadap A0: 0,89–0,98 (diukur saat banyak proses berjalan, jadi hanya indikatif). Bank reservoir 3 MB.

## Keterbatasan
- Fitur direkonstruksi dari logit **fp16**; fitur fp32 tidak tersimpan. Ini definisi TRIADE-FCS yang dilaporkan.
- Replay-ratio mensubsampel batch tersimpan; trajektori prompt tetap dari run dengan fraksi unknown 0,5.
- Hanya 11 klaster (near: 4), jadi CI per kelompok bersifat indikatif. Near/far bukan uji yang dipraregistrasi.
- Pemilihan konfigurasi memakai satu unit dev yang far OOD (Places365). Dev tidak bisa memperlihatkan kerugian di near OOD.
- Q1 ditafsirkan sebagai larangan ekstraksi GPU. Karena fitur asli tidak tersimpan, replay berjalan dengan fitur rekonstruksi; ekstraksi fp32 (≈ 18,5 jam GPU untuk cabang A) tidak dijalankan.
