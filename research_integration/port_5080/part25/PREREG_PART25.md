# PREREG PART 25: reference kalibrasi khusus peran untuk cabang A TRIADE (CPU replay, RTX 5080 host)

Ditulis 18 Des 2026, branch `part25-role-ref`, **sebelum** ada angka dev atau test dari arm A1–A6.
Kode: `research_integration/port_5080/part25/part25_role_ref.py` (di-commit bersama berkas ini).
Perubahan setelah commit ini hanya boleh lewat amandemen `A25-x` bertanggal di akhir berkas, disertai daftar angka yang sudah terlihat.
Pemilihan konfigurasi dev ditulis otomatis ke `dev_selected.json` dan di-commit sebelum angka test.

## 1. Hipotesis
- **H1:** reference cabang A tanpa label yang condong ke unknown (E-topq) menaikkan AUROC dan H dibanding full batch.
- **H2:** memori lintas batch atas reference itu menaikkan H dibanding full batch, terutama saat fraksi unknown rendah.
- **H3:** gain H2 berasal dari seleksi + memori, bukan dari memori saja.

## 2. Sistem dan yang tidak berubah
- Basis = TRIADE-FCS (T-M1-FCS), persis `sm15_fcs_analyze.stream`:
  - kelas = argmax ½(logsm K2_V(PO_LR_MLL2) + logsm D);
  - skor = Z(lse FC(W⁺(K2_A(PO_LR_ALL) − b))) + Z(lse D).
- Yang diubah hanya **populasi reference** untuk dua kalibrasi cabang A, yaitu K2 diagonal (mean, std) **dan** EMAFC (mean, kovarians).
  - Peta selalu diterapkan ke semua sampel.
  - Shrinkage FC tetap 0,9C + 0,1diag C, dengan target sumber 30k (sha `9dd99626…`).
  - μ_S, σ_S tetap `source_stats_3060.pt`.
- Cabang V, fusi kelas, DINOv2, dan RunningZ (δ 0,99) tidak diubah. Kelas dihitung sekali per unit dan dipakai bersama semua arm.
- Fitur = rekonstruksi dari logit fp16 tersimpan (tidak ada fitur fp32; lihat `G0_inventory.md`).
- GPU tidak dipakai.

## 3. Arm
`n(q) = round(|batch|·q/100)`. Seleksi per batch; urutan `argsort` stabil.

| Arm | reference cabang A | label |
|---|---|---|
| A0 | full batch, EMA 0,9 (= TRIADE-FCS) | tidak |
| A1(q) | E-topq: n(q) sampel dengan **lse logit mentah PO_LR_ALL paling rendah** (energi tertinggi = paling mirip unknown; definisi PART 22 C.4 dengan F → A), EMA 0,9 | tidak |
| A2(q, mem) | seleksi A1(q) + memori: `ema0.99` (ρ_m 0,99 pada EMA K2 dan FC), `res256`, `res1024` (reservoir uniform N fitur per kalibrasi; momen = momen bank setelah batch t dimasukkan) | tidak |
| A3(mem) | full batch + memori yang sama dengan A2 terpilih | tidak |
| A4(q) | subset acak ukuran n(q) (RNG per unit, crc32) | tidak |
| A5(q) | ORACLE unknown, ukuran n(q) (kalau unknown di batch < n(q): semuanya) | **diagnostic** |
| A6(q) | ORACLE known, ukuran n(q) | **diagnostic** |

Aturan populasi (sama dengan PART 22 C.2):
- A0 selalu meng-update (identik dengan `FK.K2`/`EMAFC`).
- Arm terpilih: populasi < 8 → state tidak di-update; kalau state masih kosong, inisialisasi dari seluruh batch (dihitung sebagai fallback).
- Memori di-reset per stream × seed dan dibawa lintas domain.
- Batch pertama dengan memori kosong memakai statistik seleksi batch itu (A1).

**Tafsir yang dibekukan (ρ_m 0,9).** K2 dan FC TRIADE-FCS sudah memakai EMA 0,9. Jadi A2 dengan `ema0.9` secara konstruksi identik dengan A1.
- Varian ini dihitung di dev hanya sebagai gate identitas **G-id** (selisih harus 0).
- Varian ini tidak ikut pemilihan A2, karena tidak menambah memori.
- Ruang pilihan A2 = q ∈ {25, 50} × mem ∈ {ema0.99, res256, res1024} = 6 konfigurasi.

## 4. Data dan split (sama dengan PART 22)
- **Dev:** IN-C sev 5, Places365, seed 1 (1 unit, 15 domain).
- **Test primer:** IN-C 5 stream non-dev (textures, inaturalist, sun, ssb_hard, ninco) × seed 1–3 = 15 unit, plus LAION-C int 3, 6 stream × seed 1–3 = 18 unit. Total 33 unit.
  - Unit = benchmark × stream × seed (rata-rata domain).
  - Klaster bootstrap = benchmark × stream (11 klaster).
  - Hasil per benchmark dilaporkan terpisah (deskriptif).
- **Held-out (deskriptif + G3):** LAION-C int 1, 6 stream × seed 1–3 (18 unit).
- IN-C Places365 seed 2–3 tidak dipakai.
- Near = ssb_hard, ninco; far = sisanya.

## 5. Pemilihan di dev (otomatis, `mode_dev`)
- Skor = rata-rata H fusi 15 domain unit dev.
- q* (untuk A1, A4, A5, A6) = argmax H atas A1(25), A1(50).
- (q, mem) A2 = argmax H atas 6 konfigurasi §3. A3 memakai mem A2 terpilih.
- Seri (< 1e-9) → urutan daftar (q 25 sebelum 50; ema0.99, res256, res1024).
- Test dijalankan **sekali** dengan konfigurasi ini. Hyperparameter tidak dipilih ulang.

## 6. Metrik
Per domain:
- ACC known;
- AUROC dan FPR95 skor fusi;
- AUROC_A dan FPR95_A skor cabang A sendiri;
- H fusi;
- ukuran reference, pangsa unknown di reference (label, hanya pelaporan), jumlah fallback.

Agregasi:
- Unit = rata-rata domain.
- Benchmark = rata-rata unit (macro antar stream).
- ± = SD antar seed dari rata-rata stream.

Biaya: detik CPU per domain untuk arm cabang A, termasuk K2, FC, dan RZ, relatif terhadap A0 dalam proses yang sama; ditambah MB bank memori.

## 7. Uji dan gate
Statistik:
- `part20_k2x.boot`: cluster bootstrap, B 10000, seed 0, percentile 95 %, p dua sisi dari distribusi bootstrap.
- Holm atas keluarga primer {P1, P2, P3}, α 0,05.
- PASS uji P = mean > 0, CI bawah > 0, dan Holm menolak.

| ID | definisi (test primer, 33 unit, 11 klaster) | jenis |
|---|---|---|
| P1 (H1) | ΔH(A1 − A0) > 0 | primer |
| P2 (H2) | ΔH(A2 − A0) > 0 | primer |
| P3 (H3) | ΔH(A2 − A3) > 0 | primer |
| S1 | replay-ratio: [ΔH(A2 − A0) di r 0,10] − [ΔH(A2 − A0) di r 0,50] > 0, per unit; dilaporkan mean dan CI, **tanpa** klaim konfirmatori | sekunder |
| G1 | dev: (AUROC A1 − A0)/(AUROC A5 − A0), AUROC fusi, ≥ 0,50 (AUROC_A dilaporkan berdampingan) | kelayakan |
| G2 | ΔH(A1 − A4) test primer: mean > 0 dan CI bawah > 0 | kontrol |
| G3 | untuk A2 terpilih (A1 dilaporkan juga): tidak ada benchmark (IN-C test, LAION-C int 3, LAION-C int 1) dan tidak ada benchmark × stream (rata-rata seed) dengan ΔH vs A0 < −0,30 | keamanan |
| G4 | ACC setiap arm = ACC A0 per domain, maks \|Δ\| ≤ 1e-6 | integritas (Q5) |
| G-label | semua arm non-oracle di test: skor cabang A bitwise identik saat label dipermutasi (1 unit LAION-C int 3 ninco s2) | integritas (Q4) |
| G-id | A2(q, ema0.9) = A1(q) di dev, maks \|Δ\| = 0 | integritas |
| R0 | A0 replay = SM15 T-M1-FCS per benchmark: \|ΔH\| ≤ 0,10 dan \|ΔAUROC\| ≤ 0,10 (selisih per domain juga dilaporkan) | gate berhenti |

**Keputusan** (ditulis di SUMMARY):
- **GO:** P2 dan P3 lolos setelah Holm, dan G2, G3, G4 lolos.
- **PARTIAL:** P1 atau P2 lolos tetapi P3 gagal, atau G2 gagal.
- **NO-GO:** P1 dan P2 sama-sama gagal. Laporkan juga headroom A5 − A0.

Gate yang gagal = HARD FAIL untuk klaim yang bergantung padanya: G1 → klaim "estimator menutup gap oracle", G2 → klaim "seleksi", G3 → klaim keamanan, G4/G-label → semua.

## 8. Sweep fraksi unknown (replay-ratio)
- Tidak ada run TRIADE per rasio (PO_LR_ALL / PO_LR_MLL2 hanya ada di r 0,5). Jadi dipakai **replay-ratio**.
- Di setiap batch 64 yang tersimpan, known dan unknown disubsampel (RNG crc32 per unit × domain × r) supaya fraksi unknown = r.
  - Kalau fraksi asli < r, semua unknown dipertahankan dan known dikurangi; kalau ≥ r, sebaliknya.
  - Label dipakai hanya untuk konstruksi data ini.
- Trajektori prompt **tidak** mengikuti rasio baru (keterbatasan): logit tetap dari run r 0,5.
- r ∈ {0,10, 0,25, 0,50, 0,75, 0,90}. r 0,50 juga disubsampel (bukan run asli), supaya konstruksi seragam.
- Cabang V, kelas, dan RunningZ juga berjalan pada batch tersubsampel.
- Arm A0, A1, A2, A3, A5, pada test primer (33 unit).

## 9. Angka yang sudah terlihat sebelum prereg ini
- TRIADE-FCS (A0) per domain, SM15 stage 1/2. R0 sedang dijalankan saat berkas ini ditulis dan hanya mereproduksi A0.
- PART 22: E-topq pada cabang **F** (PO_LR, K2 saja, tanpa FC, mode Single/Dual), bukan cabang A TRIADE.
  - top50|S IN-C +0,06, LAION-C +0,08, int 1 +0,23 ΔH vs P1;
  - E-topq 25 IN-C −0,35;
  - estimator negatif di r ≥ 0,75 (cabang F).
- PART 21: w* = 1 (populasi berbobot unknown) di semua unit pada cabang F; ACC −0,1 bila dipakai untuk klasifikasi.
- PART 20/22: P7 (oracle unknown) − P1 pada F+K2: H +0,90 / +0,60, AUROC +2,37 / +4,37.
- Belum pernah dihitung: reference apa pun selain full batch pada cabang A TRIADE, memori reservoir, FC dengan reference terpilih.

## 10. Output
Folder `part25/`:
- `G0_inventory.md`, `R0_repro.csv`, `R0_summary.json`;
- `dev_grid.csv`, `dev_selected.json`;
- `test_main.csv`, `test_bootstrap.csv`, `ratio_sweep.csv`, `cost.csv`, `G_label.json`;
- `F25_1_arms.pdf`, `F25_2_ratio.pdf`;
- `SUMMARY_PART25.md`.

Checkpoint per unit: `$VRDD_5080_ROOT/PART25/ckpt/` (lokal).
