# PART 19 / SM15 TRIADE-FCS: ringkasan (RTX 5080)

Protokol: `strong_method/PROTOCOL_SM15_TRIADE_FCS.md` (dibekukan di main c7c2df3, ditambah amandemen A15-L1). Detail: `STAGE1.md`,
`STAGE2.md`, `stage1_per_domain.csv`, `stage2_per_domain.csv`, `stage*_verdict.json`.

## Verdict

| Stage | Data | Verdict |
|---|---|---|
| 1 (CPU, citra yang sudah dilihat) | IN-C sev 5 + LAION-C int 3, seed 1-3 | **PASS** |
| 2 (GPU, held-out) | LAION-C int 1, seed 1-3 | **CONFIRMED** |

TRIADE-FCS (T-M1-FCS) menjadi sistem TRIADE. Di paper, sistem ini wajib dilaporkan dengan pengungkapan anggaran sumber
(satu mean dan kovarians offline dari 30k fitur sumber) dan ablasi lengkap: T, T-M1, T-M1-FCDIAG, T-M1-FCS. Tidak ada
angka PACE yang berubah.

### Gate

| Gate | Nilai | Status |
|---|---|---|
| P1 (T, PACE = tables_part2) | max \|d\| 0,0 | PASS |
| P2 (T-M1 = SM13 stage 2) | max \|d\| 0,0 | PASS |
| P3 (label identik per domain) | stage 1 dan stage 2 | PASS |
| P4 port (T-FCS − T), IN-C | 5080 +0,9503 vs 3060 +0,9543 | PASS (toleransi 0,20) |
| P4 port (T-FCS − T), LAION int 3 | 5080 +0,2209 vs 3060 +0,2103 | PASS (toleransi 0,20) |
| P5 sha file source stats | `9dd99626…` | PASS |
| A15-L1 (i) urutan cache int 1 | path, label dan batch_idx identik dengan list, 6 stream | PASS |
| A15-L1 (ii) paritas harness | A0 bitwise sama dengan cache (3 batch); bootstrap batch 0 semua arm cocok | PASS |
| Inventaris int 1 | 359.424 / 359.424 file ada | lengkap |

### Aturan (mean [CI95], menang)

| Aturan | Perbandingan | Hasil | Ambang | OK |
|---|---|---|---|---|
| S1a | IN-C T-M1-FCS − T-M1, ΔH | +1,112 [+0,434, +1,864], 48/75 | ≥ +0,50, CI bawah > 0, ≥ 45/75 | ya |
| S1b | IN-C T-M1-FCS − PACE, ΔH | +1,248 [+0,731, +1,819], 69/75 | ≥ +0,30 | ya |
| S1c | LAION int 3 T-M1-FCS − PACE, ΔH | +1,945 [+1,508, +2,421], 33/36 | ≥ +0,30 | ya |
| S1c | LAION int 3 T-M1-FCS − T-M1, ΔH | +0,217 [+0,006, +0,445], 22/36 | ≥ 0 | ya |
| S1d | IN-C T-M1-FCS − T-M1-FCDIAG, ΔAUROC | +2,420 [+0,957, +4,020], 48/75 | ≥ +0,50 | ya |
| D1 | LAION int 1 T-M1-FCS − PACE, ΔH | +1,425 [+0,929, +1,957], 32/36 | ≥ +0,30, CI bawah > 0, ≥ 24/36 | ya |
| D2 | LAION int 1 T-M1-FCS − T-M1, ΔH | +0,825 [+0,107, +1,640], 22/36 | ≥ 0 | ya |
| D3 | LAION int 1 near-OOD T-M1-FCS − T-M1, ΔAUROC | +6,512 [+5,181, +7,956], 12/12 | > 0 | ya |

Deskriptif untuk LAION int 1:

| Perbandingan | Hasil |
|---|---|
| far-OOD T-M1-FCS − T-M1, ΔAUROC | −0,769 [−1,245, −0,217], 10/24 |
| T-M1-FCS − T-M1-FCDIAG, ΔAUROC | +1,702 [+0,088, +3,499], 22/36 |
| T-M1 − PACE, ΔH | +0,600 [+0,256, +0,925], 28/36 |

## ACC / AUROC / H per arm (rata-rata domain dan seed 1-3)

| Arm | IN-C sev 5 (5 stream konfirmatori) | LAION-C int 3 | LAION-C int 1 (held-out) |
|---|---|---|---|
| PACE | 70,80 / 86,90 / 77,69 | 27,40 / 64,14 / 35,03 | 73,06 / 86,75 / 79,02 |
| T | 70,80 / 86,80 / 77,61 | 27,40 / 66,19 / 35,22 | 73,06 / 87,71 / 79,36 |
| T-M1 | 71,13 / 86,80 / 77,82 | 28,91 / 66,19 / 36,76 | 73,46 / 87,71 / 79,62 |
| T-FCS | 70,80 / 89,20 / 78,72 | 27,40 / 66,71 / 35,44 | 73,06 / 89,37 / 80,19 |
| **T-M1-FCS** | **71,13 / 89,20 / 78,93** | **28,91 / 66,71 / 36,98** | **73,46 / 89,37 / 80,44** |
| T-M1-FCDIAG | 71,13 / 86,78 / 77,81 | 28,91 / 66,19 / 36,77 | 73,46 / 87,67 / 79,60 |

## Per stream: ΔAUROC / ΔH (rata-rata seed)

Near-OOD = ssb_hard dan ninco. Far-OOD = places365, textures, inaturalist dan sun. Places365 di IN-C adalah stream dev
(deskriptif).

| Stream | IN-C FCS − T-M1 | IN-C FCS − PACE | LAION int 3 FCS − T-M1 | LAION int 3 FCS − PACE | LAION int 1 FCS − T-M1 | LAION int 1 FCS − PACE |
|---|---|---|---|---|---|---|
| **near:** ssb_hard | +7,60 / +3,68 | +6,34 / +3,24 | +3,60 / +1,04 | +2,76 / +1,39 | +8,22 / +3,95 | +6,69 / +3,38 |
| **near:** ninco | +3,53 / +1,48 | +3,08 / +1,36 | +2,44 / +0,56 | +3,04 / +2,25 | +4,81 / +2,04 | +4,84 / +2,26 |
| far: places365 | +0,42 / +0,17 | +2,36 / +1,26 | −0,66 / −0,05 | −0,46 / +0,86 | +0,62 / +0,28 | +2,35 / +1,27 |
| far: textures | +1,83 / +0,72 | +1,95 / +1,06 | +0,64 / +0,12 | +1,54 / +1,90 | −1,24 / −0,44 | +1,93 / +1,05 |
| far: inaturalist | −0,42 / −0,13 | −0,19 / +0,13 | −1,96 / −0,18 | +6,98 / +3,59 | −0,78 / −0,27 | −0,25 / +0,19 |
| far: sun | −0,52 / −0,19 | +0,32 / +0,46 | −0,92 / −0,19 | +1,55 / +1,69 | −1,68 / −0,61 | +0,18 / +0,40 |

Polanya konsisten di ketiga set data. FC menaikkan near-OOD dengan kuat dan menurunkan far-OOD sedikit
(iNat, SUN, dan Textures di int 1) terhadap T-M1. Terhadap PACE, T-M1-FCS menang atau seri di hampir semua stream.

## Biaya

| Item | Nilai |
|---|---|
| FC map (CPU, numpy) | 52,3 ms per batch 64 di stage 1; 38,5 ms per batch di stage 2 (rata-rata per domain) |
| Stage 2 GPU, estimasi (`COST_ESTIMATE.json`) | 15,06 jam |
| Stage 2 GPU, aktual (wall chain) | 53.660 s ≈ 14,9 jam |

Stage 2 terdiri dari cache P1, DINOv2 dan 108 unit harness. Ada 61 langkah DONE dan 0 BLOCKED.

## Amandemen

**A15-L1** (commit `b8d51d1`, 2026-12-12), ditulis sebelum ada angka intensitas 1.

Isinya:
- Intensitas 1 dialihkan di memori lewat file baru: `laion_c/patch_i1.py`, `laion_c/sm_patch_i1.py`,
  `port_5080/build_p1_laion1.py`, `port_5080/run_sm_laion1_linux.py`, `port_5080/run_stream_laion1.sh` dan
  `port_5080/sm15_stage2_chain.sh`.
- Gate referensi 3060 diganti dengan gate urutan (i) dan gate paritas harness (ii).
- `src_stats_ml.pt` di `work_laion1` adalah salinan byte dari file int 3 (sha identik).
- DINOv2 dijalankan tanpa `--ref`, jadi tidak ada nilai agreement.

Yang sudah terlihat sebelum amandemen: hasil stage 1 (PASS) dan inventaris file intensitas 1. Belum ada citra intensitas 1
yang dijalankan.

Tidak ada amandemen lain. Ambang, estimator FC, file sumber dan arm tidak diubah.

## Status akhir

Tidak ada job yang masih berjalan, GPU idle. Semua stage sudah di-commit dan di-push ke `setup-5080`.
