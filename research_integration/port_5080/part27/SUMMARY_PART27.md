# SUMMARY PART 27: kontribusi prompt dan kolaps/drift token

19 Des 2026, branch `part27-prompt-diag`. Semua angka dari `D1_arms.csv`, `D1_decomp.csv`, `D2_final.csv`, `D2_tokens.csv`, `RESULTS.json`.
Prereg: commit `8bda436` (sebelum angka PART 27); amandemen A27-1 `861a759`, A27-2 `78114ec` (keduanya sebelum angka arm D1). SHA-256 berkas prereg: versi `8bda436` `7ef66172…`, versi akhir dengan amandemen `7c72882b…`.
Test: IN-C 5 stream × 3 seed (15 unit) dan LAION-C int 3 6 stream × 3 seed (18 unit). CI = cluster bootstrap 95%, klaster = stream (5 dan 6), B = 10000.

## Status
| ID | Status | Angka |
|---|---|---|
| R0 | **PASS** | B3 = A0 PART 25 di 52/52 unit, selisih maks 1,4e-14 |
| K1 (s_P < 0,25) | FAIL | lihat K2 |
| **K2 (s_P ≥ 0,50)** | **PASS, tipis di IN-C** | IN-C **0,528** [0,495, 0,565]; LAION-C **0,649** [0,633, 0,665] |
| K3 | tidak berlaku | K2 terpenuhi |
| K4 (prompt A merusak AUROC) | **FAIL** | B5 − B1 positif: IN-C +1,94 [+1,55, +2,38], LAION-C +3,56 [+2,70, +4,45]; 33/33 unit |
| C1 (kolaps) | **FAIL** | 0/33 unit di V dan A; kosinus akhir tertinggi 0,112, rank efektif akhir terendah 5,97 |
| C2 (drift > 1) | **PASS** | 33/33 unit di V dan A; median 75 (V) dan 58 (A) kali ‖P_0‖ |

Jumlah perbandingan di `D1_decomp.csv`: 465, tanpa koreksi Holm (diagnostik).

## D1. Arm pada test (rata-rata ± std antar seed)
B0 = prompt beku tanpa kalibrasi, B1 = beku + kalibrasi, B2 = adaptif tanpa kalibrasi, B3 = TRIADE-FCS, B4 = hanya V adaptif, B5 = hanya A adaptif.

| Arm | IN-C ACC | AUROC | H | LAION-C ACC | AUROC | H |
|---|---|---|---|---|---|---|
| B0 | 64,10 ± 0,25 | 79,07 ± 0,09 | 70,40 ± 0,17 | 16,69 ± 0,19 | 58,65 ± 0,09 | 21,51 ± 0,28 |
| B1 | 65,46 ± 0,15 | 87,26 ± 0,07 | 74,43 ± 0,12 | 20,24 ± 0,12 | 63,15 ± 0,22 | 26,94 ± 0,17 |
| B2 | 70,97 ± 0,06 | 86,62 ± 0,13 | 77,62 ± 0,07 | 28,54 ± 0,02 | 66,19 ± 0,49 | 36,36 ± 0,08 |
| **B3** | **71,13 ± 0,04** | **89,20 ± 0,04** | **78,93 ± 0,03** | **28,91 ± 0,03** | **66,71 ± 0,53** | **36,98 ± 0,13** |
| B4 | 71,13 ± 0,04 | 87,26 ± 0,07 | 78,16 ± 0,06 | 28,91 ± 0,03 | 63,15 ± 0,22 | 36,37 ± 0,04 |
| B5 | 65,46 ± 0,15 | 89,20 ± 0,04 | 75,10 ± 0,10 | 20,24 ± 0,12 | 66,71 ± 0,53 | 27,18 ± 0,18 |

## D1. Dekomposisi
| Kontras | IN-C ΔACC | ΔAUROC | ΔH | LAION-C ΔACC | ΔAUROC | ΔH |
|---|---|---|---|---|---|---|
| P = B3 − B1 (prompt) | +5,68 | +1,94 | **+4,51** [+4,39, +4,63] | +8,68 | +3,56 | **+10,04** [+9,65, +10,62] |
| K = B3 − B2 (kalibrasi) | +0,16 | +2,58 [−0,02, +5,59] | +1,31 [+0,19, +2,73] | +0,37 | +0,52 [−0,79, +2,01] | +0,62 [+0,38, +0,90] |
| I (interaksi) | −1,19 | −5,61 | −2,71 [−3,57, −1,74] | −3,17 | −3,98 [−8,14, +0,37] | −4,81 [−5,23, −4,27] |
| T = B3 − B0 | +7,03 | +10,13 | +8,53 [+8,07, +8,96] | +12,22 | +8,06 | +15,47 [+14,94, +16,11] |
| B4 − B1 (prompt V) | +5,68 | 0 | +3,73 | +8,68 | 0 | +9,42 |
| B5 − B1 (prompt A) | 0 | +1,94 | +0,67 | 0 | +3,56 | +0,24 |

Near = ssb_hard dan ninco; hanya 2 klaster per benchmark, jadi CI near tidak bisa diandalkan.

| | IN-C near | IN-C far | LAION-C near | LAION-C far |
|---|---|---|---|---|
| P, ΔAUROC | +2,19 | +1,78 | +2,73 | +3,97 |
| P, ΔH | +4,37 | +4,59 | +9,66 | +10,23 |
| K, ΔAUROC | **+6,02** | +0,29 | +2,81 | −0,63 |
| K, ΔH | +2,83 | +0,30 | +0,99 | +0,44 |
| s_P | 0,483 | 0,561 | 0,657 | 0,645 |

Yang terbaca:
1. **Adaptasi prompt adalah penyumbang H terbesar, dan hampir semuanya lewat cabang V (ACC).** Prompt A menambah AUROC secara konsisten, tetapi kecil di H.
2. **Interaksi negatif.** Prompt dan kalibrasi sebagian memperbaiki hal yang sama. Karena itu porsi prompt bergantung pada urutan: s_P (prompt ditambahkan terakhir) adalah porsi terkecilnya. Kalau prompt ditambahkan lebih dulu, (B2 − B0)/T = 0,85 di IN-C dan 0,96 di LAION-C (hitungan tambahan, tidak di prereg).
3. **Setelah prompt beradaptasi, kalibrasi terutama membantu near-OOD.** Di far, ΔAUROC-nya sekitar nol.

## D1 sekunder (tidak mengubah status)
- **Token acak P_0 sendiri merugikan.** B1 − S1 (S1 = ViT tanpa token, terkalibrasi) = −1,09 H di IN-C dan −0,61 di LAION-C. Jadi 1,09 dari 4,51 H milik P di IN-C hanya memulihkan kerugian itu.
- **Terhadap ViT tanpa token:** P' = +3,42 H di IN-C dan +9,43 di LAION-C; s_P' = 0,454 [0,411, 0,507] dan 0,647 [0,622, 0,669]. Dengan pembanding ini IN-C berada di bawah 0,50. **K2 di IN-C bergantung pada pilihan pembanding.**
- **Tanpa DINOv2:** P = +9,50 H di IN-C dan +22,39 di LAION-C; s_P = 0,489 dan 0,801. DINOv2 menutup sebagian besar manfaat yang sama. DINOv2 pada B3 menambah ACC (+4,07 dan +1,62) tetapi menurunkan AUROC (−2,28 [−3,21, −1,26] dan −2,38 [−5,48, +0,90]).

## D2. Token prompt (median dan rentang antar unit test, akhir stream)
| | Kosinus antar token | Rank efektif (1–8) | Drift ‖P−P₀‖/‖P₀‖ | Kosinus ke P_0 |
|---|---|---|---|---|
| IN-C V | 0,067 (0,048–0,086) | 6,80 (6,28–7,11) | 50,0 (45,0–53,6) | −0,004 |
| IN-C A | 0,065 (0,046–0,084) | 6,92 (6,39–7,09) | 55,3 (46,1–61,4) | −0,004 |
| LAION-C V | 0,065 (0,053–0,103) | 7,30 (6,28–7,61) | 86,1 (74,4–90,7) | −0,004 |
| LAION-C A | 0,087 (0,049–0,112) | 7,19 (5,97–7,68) | 59,0 (55,0–150,7) | +0,008 |

- Token tidak kolaps. Di IN-C rank efektif turun ke sekitar 4,9 setelah domain pertama, lalu naik lagi ke sekitar 7.
- Token akhir tidak lagi menyerupai P_0, dan lebih dari separuh drift akhir (55% sampai 107%, median per cabang) sudah tercapai di akhir domain pertama. Setelah batch pertama saja norma prompt sudah sekitar 56, dari 2,83. Drift besar bukan bukti kerusakan: run yang sama memberi P positif di semua unit. P_0 juga hanya inisialisasi acak bernorma kecil (≈ 2,83), jadi rasio terhadapnya mudah menjadi besar.
- Spearman per segmen (deskriptif): di IN-C, rank efektif vs H cabang V 0,61 (0,44–0,75) dan vs AUROC cabang A 0,59 (0,35–0,68); di LAION-C tidak konsisten tanda (6 domain per unit). Rank naik seiring posisi stream dan urutan domain menentukan kesulitan, jadi ini tidak bisa dibaca kausal.

## Apa artinya untuk prompt TRIADE
K2 terpenuhi: adaptasi prompt penting, jadi menurut aturan prereg perbaikannya layak dikejar dan tidak ditunda. Namun data ini **tidak mendukung kedua arah yang tersedia**. Kejar diversity: tidak, karena token tidak kolaps (C1 FAIL). Kejar objective A (PART 23): tidak ada bukti langsung, karena prompt A yang sekarang menaikkan AUROC di 33/33 unit (K4 FAIL). **Rekomendasi: tidak ada tindakan sekarang, tidak menambah loss baru.** Kalau prompt tetap akan diperbaiki, sasaran dengan pengaruh terbesar pada H adalah cabang V, dan drift (C2) diuji sebagai risiko forgetting di PART 26. PART 27 mengukur sumbangan prompt yang ada sekarang, bukan ruang perbaikan yang tersisa; besarnya sumbangan tidak menjamin prompt yang lebih baik akan menambah H.

## Keterbatasan
- **K2 tipis di IN-C:** 0,528, batas bawah CI 0,495, near 0,483, dan 0,454 terhadap ViT tanpa token. Aturan prereg memakai titik estimasi, jadi statusnya tetap PASS, tetapi "lebih dari separuh" tidak boleh ditulis sebagai temuan kuat untuk IN-C.
- **C2 bukan uji buta:** norma prompt satu run sudah terlihat sebelum prereg (tercatat di prereg §0).
- **dtype:** logit semua arm disimpan fp16 dan fitur direkonstruksi dari logit itu; sama untuk semua arm. Snapshot prompt fp32. Selisih gate kesetaraan run beku ≤ 0,004 (batas 0,05).
- Hanya 5 dan 6 klaster; CI bersifat indikatif. Semua unit sudah pernah dipakai di PART sebelumnya.
- Snapshot prompt hanya di batas domain; dinamika dalam domain tidak teramati selain norma per batch.
- D1 sempat berjalan sekitar 11 menit bersamaan dengan PART 25 (A27-1); perhitungannya deterministik, jadi angka tidak terpengaruh.
- Laporan pertama gagal saat menggambar F27_1 (posisi legenda tidak didukung matplotlib terpasang). Perbaikan `cc8717c` hanya menyentuh gambar; CSV D1 dan R0 identik sebelum dan sesudah.

## Sel BLOCKED dan run GPU yang dibutuhkan
BLOCKED: B0, B1, B4, B5 (serta P, I, T, s_P) di LAION-C int 1. B2, B3, dan K tersedia: K = +1,01 H [−0,18, +2,53].

| Run | Domain | Waktu | VRAM | Disk |
|---|---|---|---|---|
| Prompt beku int 1, 6 stream × 3 seed (satu pass untuk 3 seed) | 36 | ≈ 0,5 jam GPU | 1,3 GiB | ≈ 1,9 GB |
| Source-only int 1, hanya untuk gate kesetaraan | 36 | ≈ 0,2 jam GPU | 1,0 GiB | < 1 GB |

Belum dijalankan, menunggu persetujuan. Hasilnya deskriptif (held-out) dan tidak mengubah status K1–K4.

## Usulan hook logging
Simpan P_t (fp32, `saved` dan `live`) di batch 0–9, lalu setiap N = 10 batch, dan di setiap batas domain, beserta P_0 dan hash-nya. Satu prompt 8 × 768 fp32 = 25 KB, jadi sekitar 19 MB per cabang per stream IN-C. Baca saja, tidak mengubah adaptasi. Batch awal perlu disimpan rapat karena lompatan terbesar terjadi di sana.

## Berkas
`PREREG_PART27.md`, `G0_inventory.md`, `R0_repro.csv`, `D1_arms.csv`, `D1_decomp.csv`, `D2_tokens.csv`, `D2_final.csv`, `RESULTS.json`, `F27_1_decomp.pdf`, `F27_2_tokens.pdf`. Ulangi laporan: `python -m research_integration.port_5080.part27.part27_diag report`.
