# Prompt Bagian 6 (RTX 5080): benchmark metode pembanding OCTTA secara NATIVE (tabel + diagram)

Tujuan: menjalankan DOCO dan semua metode pembanding dari repo DOCO **persis seperti rilis aslinya (native)**, lalu membuat
tabel dan diagram perbandingan dengan metode kita. Semua angka dari 5080.

Metode (nama `MODEL.ADAPTATION` dan cfg native `imagenet/cfgs/ood_<m>.yaml`):
source, tent, eata, eatacome, eataunient, sar, sarcome, cotta, ostta, vida, stamp, dpcore, **doco**.

**Keputusan peneliti (2026-11-27):** koreksi preprocessing P1 (Normalize 0.5) adalah bagian dari metode kita. Karena itu
**tidak ada metode pembanding yang memakai P1, termasuk DOCO.** Semua pembanding memakai pipeline native A0
(`CenterCrop(224) + ToTensor`, tanpa Normalize tambahan), dengan script, cfg, dan evaluator native. Jangan pakai
factory transform `preprocessing_table1/runtime.py` untuk Bagian 6.

**Izin GPU:** prompt ini adalah izin GPU eksplisit untuk Bagian 6, dengan antrean di bagian 5. Satu job GPU pada satu waktu
dari pihak kita. Berbagi GPU dengan job user lain boleh untuk run akurasi, selama total VRAM < 14 GiB dan job itu tidak
diganggu. Catat di log; angka waktu dari run yang berbagi GPU tidak dipakai.

**Lanjut otomatis:** setelah setiap laporan stage, langsung lanjut. Berhenti hanya untuk HARD FAIL atau BLOCKED (hanya
metode terkait) atau keputusan di luar prompt ini.

## 0. Aturan tetap
- Jangan ubah DOCO upstream, `imagenet/method/*.py`, `octta_*.py`, atau cfg native. Hyperparameter = cfg native, tanpa
  tuning; catat di manifest.
- Penyimpanan logit per sampel hanya boleh lewat file wrapper baru yang tidak mengubah perhitungan (hook baca-saja pada
  output). Buktikan pada 1 domain bahwa metrik native dengan wrapper identik dengan tanpa wrapper.
- Label hanya untuk evaluasi.
- Tidak ada unduhan tanpa izin. Checkpoint atau data yang tidak ada → BLOCKED untuk metode itu saja; lapor dan lanjut.
- SSD /mnt/data_recovery read-only. Jangan menghapus apa pun; run gagal dipindah ke `runs/_blocked_rw` atau `failures/`.
- Angka 5080 tidak dicampur dengan angka 3060.
- Commit ke setup-5080, tanpa npz/pt. Semua file teks LF (`grep -c $'\r'`). Akhiri pesan commit dengan:
  `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`

## 1. Audit sebelum run penuh (CPU dan smoke)
1. **Native murni.**
   - Jalankan lewat `imagenet/octta_main.py` dengan cfg native (pola `imgnetcXratio_octta.sh`: NUM_ID 5000, OOD ratio 50%,
     severity 5, batch 64, seed 1).
   - Catat transform target aktual tiap metode, termasuk view STAMP dan augmentasi CoTTA/ViDA, lalu buktikan tidak ada
     Normalize P1 yang masuk ke proses.
2. **Stream identik antar metode.**
   - Daftar sampel, urutan, dan batch harus sama untuk semua metode per stream. Gate: sample_id_sha256 dan jumlah batch
     per domain sama di semua metode.
   - Bandingkan juga dengan cache P1 DOCO kita. Daftar sampel seharusnya sama, karena P1 hanya mengganti transform.
   - Reset hanya di awal stream; 15 domain kontinu.
3. **Skor deteksi.**
   - Kolom utama = skor native tiap metode, yaitu yang dihitung evaluator `octta_metrics.py`. Itu definisi rilis asli.
   - Kolom tambahan = AUROC energi dari logit (lse; skor lebih tinggi = known), supaya bisa dibandingkan dengan tabel
     kita. Beri label jelas.
   - H = 2·ACC·AUROC/(ACC+AUROC), dihitung per domain lalu dirata-rata.
4. **Checkpoint dan source khusus metode** (kutip file:baris):
   - **ViDA** butuh `cfg.TEST.ckpt` (`--checkpoint`, default `.../imagent_vit_vida.pt`, `conf.py:253`). Cek apakah ada di 5080. Kalau tidak ada: BLOCKED.
   - **EATA, EATA-COME, EATA-UniEnt, SAR, DPCore, OSTTA:** catat data source yang dipakai (Fisher atau statistik dari
     ImageNet train: jumlah, seed, path). Data source tidak boleh dari target.
5. **Sanity DOCO native:** bandingkan rata-rata DOCO native seed 1 dengan angka paper DOCO dan dengan A0 3060
   (FULL_TABLE1 A0, hanya dilaporkan, tidak digabung ke tabel). Selisih besar → laporkan sebagai temuan, jangan
   "diperbaiki".

## 2. Smoke dan estimasi biaya
Untuk setiap metode: Places365, 1 domain, seed 1.
- Cek: tidak ada NaN, jumlah sampel benar, puncak VRAM, dan detik per domain (catat apakah GPU sedang dipakai bersama).
- Tulis `baselines/COST_ESTIMATE.json` dengan jam per metode dan per tier, untuk GPU kosong maupun berbagi.
- Laporkan, lalu lanjut otomatis.

## 3. Tier run
| Tier | Isi |
|---|---|
| B1 | IN-C sev 5, 6 OOD × 15 domain, **seed 1**, semua metode yang lolos (termasuk DOCO native) |
| B2 | LAION-C intensity 3, 6 OOD × 6 domain, seed 1, semua metode (definisi native `laioncXseverity_octta.sh`) |
| B3 | seed 2–3 untuk IN-C: jalan hanya kalau B1+B2 aktual ≤ 60 jam GPU; kalau lebih, hanya DOCO + 3 baseline terkuat menurut H di B1 (aturan dikunci sekarang) |

Untuk setiap run: resume-safe di batas domain, ada pemeriksaan NaN/Inf, jumlah sampel dan hash dicek per domain, dan
waktu jam dinding nyata dicatat.

## 4. Tabel dan diagram (CPU, `port_5080/baselines/report_baselines.py`, file baru)
Output di `research_integration/port_5080/BASELINES/`:
- `baselines_per_domain.csv`: run_id, metode, benchmark, seed, OOD, korupsi, posisi domain, n, ACC, AUROC_native,
  AUROC_energy, H_native, H_energy, runtime_sec, VRAM, config_hash, git_commit, status, gpu_shared.
- `TABLE_BASELINES_5080.md` dan `.tex`:
  - Format IEEE seperti `paper_tables/TABLES_PACE_5080_paper.tex`: per OOD ACC/AUROC, lalu rata-rata ACC/AUROC/H.
  - Baris: semua pembanding native termasuk DOCO, lalu metode kita PACE dan TRIADE dari TABLES_PART2_5080 (angka
    disalin, tidak dihitung ulang). Baris metode kita diberi tanda bahwa preprocessing P1 adalah bagian dari metodenya.
  - Tebal = terbaik, garis bawah = kedua. IN-C dan LAION dipisah. Seed 1 saja diberi tanda.
- Diagram (Matplotlib, PDF + PNG, siap publikasi, label dan satuan jelas, tanpa dekorasi):
  - **B-F1** bar berkelompok ACC / AUROC / H per metode (IN-C dan LAION), metode kita disorot.
  - **B-F2** H per domain sepanjang urutan 15 korupsi (kurva kontinual) untuk DOCO, 4 baseline terkuat, PACE, TRIADE.
  - **B-F3** heatmap metode × OOD (H).
  - **B-F4** H vs waktu per domain, hanya dari run saat GPU kosong.
- Uji berpasangan (deskriptif): PACE − DOCO native, TRIADE − DOCO native, PACE − baseline terkuat, dengan CI bootstrap
  cluster per stream seperti Part 5.

## 5. Antrean
1. Pekerjaan CPU (audit §1, wrapper logit, rencana smoke) boleh mulai sekarang, paralel dengan Part 5.
2. **Run GPU Bagian 6 masuk antrean setelah GPU tier 1 Bagian 5 (E3, M0, E8 B1) selesai, sebelum tier 2 Bagian 5.**
   Jangan dijalankan bersamaan dengan run Part 5.
3. Urutan di dalam B1: source, doco, tent, eata, sar, eatacome, sarcome, eataunient, ostta, dpcore, stamp, vida, cotta
   (yang murah dulu).

## 6. Laporan
Setelah §1–2: hasil audit (native per metode, ViDA, source data), gate wrapper, estimasi biaya, dan PASS/BLOCKED per
metode. Setelah setiap tier: jumlah selesai/gagal/pending dan tabel sementara. Akhir: tabel md/tex, 4 diagram, CSV,
manifest, dan log. Push ke setup-5080.
