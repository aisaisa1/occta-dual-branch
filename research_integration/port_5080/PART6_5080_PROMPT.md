# Prompt Bagian 6 (RTX 5080): benchmark metode pembanding OCTTA (tabel + diagram)

Tujuan: menjalankan metode pembanding yang disediakan repo DOCO pada protokol yang **identik** dengan baris DOCO+P1 di
tabel paper, lalu membuat tabel dan diagram perbandingan dengan PACE/TRIADE. Semua angka dari 5080.

Metode (nama `MODEL.ADAPTATION` dan cfg native `imagenet/cfgs/ood_<m>.yaml`):
source, tent, eata, eatacome, eataunient, sar, sarcome, cotta, ostta, vida, stamp, dpcore.
DOCO sudah ada (cache P1 dan run Bagian 1–2), jadi tidak dijalankan ulang.

**Izin GPU:** prompt ini adalah izin GPU eksplisit untuk Bagian 6, dengan urutan antrean di bagian 5. Satu job GPU pada
satu waktu dari pihak kita. Berbagi GPU dengan job user lain boleh untuk run akurasi, selama total VRAM < 14 GiB dan job
itu tidak diganggu. Catat di log kalau GPU dipakai bersama. Angka waktu dari run yang berbagi GPU tidak dipakai.

**Lanjut otomatis:** setelah setiap laporan stage, langsung lanjut ke stage berikutnya. Berhenti hanya untuk HARD FAIL
atau BLOCKED (hanya metode terkait) atau keputusan di luar prompt ini.

## 0. Aturan tetap
- Jangan ubah DOCO upstream, `imagenet/method/*.py`, `octta_*.py`, cfg native, atau file frozen. Perilaku baru masuk
  lewat wrapper atau file baru. Hyperparameter tiap metode = cfg native, tanpa tuning; catat semuanya di manifest.
- Label hanya untuk evaluasi.
- Tidak ada unduhan tanpa izin. Checkpoint atau data yang tidak ada → BLOCKED untuk metode itu saja; lapor dan lanjut ke
  metode lain.
- SSD /mnt/data_recovery read-only. Jangan menghapus apa pun; run gagal dipindah ke `runs/_blocked_rw` atau `failures/`.
- Angka 5080 tidak dicampur dengan angka 3060.
- Commit ke setup-5080, tanpa npz/pt. Semua file teks LF (`grep -c $'\r'`). Akhiri pesan commit dengan:
  `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`

## 1. Keadilan protokol (wajib, dicek sebelum run penuh)
1. **Preprocessing P1 untuk semua metode.**
   - Transform target native adalah `CenterCrop(224) + ToTensor` ke rentang [0,1] tanpa normalisasi, padahal ViT
     augreg2 mengharapkan Normalize(0.5, 0.5). Itulah beda A0 dan P1 (`research_integration/preprocessing_table1/README.md`,
     `runtime.py`).
   - Baris DOCO di tabel kita memakai P1, jadi semua baseline **juga memakai P1**, dengan factory transform yang sama
     dari `preprocessing_table1/runtime.py`. Metode dan bobotnya tidak disentuh.
   - **STAMP** memakai transform multi-view, yang ditolak runtime P1 (`runtime.py:57`). Buat wrapper yang menambahkan
     tepat satu Normalize(0.5, 0.5) di akhir setiap view. Uji dulu pada 1 batch bahwa tidak ada normalisasi ganda. Kalau
     tidak bisa dibuktikan, STAMP = BLOCKED dan dilaporkan; jangan dijalankan diam-diam dengan A0.
   - Sanity terhadap angka publikasi: jalankan juga **A0 native** untuk source dan tent saja, pada 1 stream (Places365,
     seed 1). Laporkan selisihnya terhadap paper DOCO. Hanya deskriptif.
2. **Stream identik.** Daftar sampel, urutan, dan batch harus sama dengan cache P1 DOCO per stream (sample_id_sha256 dan
   jumlah batch 156 × 64 = 9.984 per domain). Gate ini dicek per stream sebelum metrik dihitung. Reset hanya di awal
   stream; 15 domain kontinu.
3. **Skor deteksi.**
   - Kolom utama memakai AUROC **energi** (lse logit; skor lebih tinggi = known), sama dengan baris DOCO, PACE, dan TRIADE
     di tabel kita.
   - Kolom kedua memakai skor native tiap metode (yang dipakai evaluator `octta_metrics.py`) dan diberi label jelas.
   - Untuk itu simpan logit per sampel (fp16, npz, disk lokal) per domain. H = 2·ACC·AUROC/(ACC+AUROC) dihitung per
     domain, lalu dirata-rata.
4. **Checkpoint dan source khusus metode** (audit dulu, kutip file:baris):
   - **ViDA** butuh `cfg.TEST.ckpt` (`--checkpoint`, default `.../imagent_vit_vida.pt`, `conf.py:253`). Catatan memori: backbone P1 kita adalah
     timm augreg2 (safetensors 32aa…), **bukan** ViDA .pt. Cek apakah checkpoint ViDA ada di 5080 dan untuk backbone apa:
     - Kalau tidak ada: BLOCKED.
     - Kalau ada tetapi backbone-nya beda dari P1: jalankan sebagai "ViDA (checkpoint asli)" dan tulis catatan bahwa
       backbone-nya tidak sama.
   - **EATA, EATA-COME, EATA-UniEnt, SAR, DPCore, OSTTA:** catat data source yang dipakai (Fisher atau statistik dari
     ImageNet train: jumlah, seed, path). Data source tidak boleh dari target.
   - **Source** = M0 Part 5. Kalau M0 Part 5 sudah ada untuk stream yang sama, gate: ACC/AUROC harus identik.
5. **Gate parity harness.** Jalankan DOCO lewat harness baseline yang sama, 1 domain (Places365, seed 1, domain 0). Hasilnya
   harus bitwise sama dengan cache P1. Kalau gagal, harness baseline belum setara → HARD FAIL, dan tidak ada run penuh.

## 2. Smoke dan estimasi biaya
Untuk setiap metode: 1 stream (Places365), 1 domain, seed 1.
- Cek: tidak ada NaN, jumlah sampel benar, puncak VRAM, dan detik per domain.
- Lalu tulis `baselines/COST_ESTIMATE.json` dengan perkiraan jam per tier dan per metode. CoTTA, ViDA, dan STAMP
  diperkirakan jauh lebih mahal karena augmentasi dan multi-view.
- Laporkan, lalu lanjut otomatis.

## 3. Tier run
| Tier | Isi | Keterangan |
|---|---|---|
| B1 | IN-C sev 5, 6 OOD × 15 domain, **seed 1**, semua metode yang lolos | wajib, untuk tabel utama |
| B2 | LAION-C intensity 3, 6 OOD × 6 domain, seed 1, semua metode | tabel LAION |
| B3 | seed 2–3 untuk IN-C | dijalankan hanya kalau total B1+B2 aktual ≤ 60 jam GPU; kalau lebih, hanya 3 baseline terkuat menurut H di B1 (aturan pemilihan ini dikunci sekarang) |

Untuk setiap run: resume-safe di batas domain, ada pemeriksaan NaN/Inf, jumlah sampel dan hash dicek per domain, dan
waktu jam dinding nyata dicatat. Run yang identik tidak dijalankan dua kali.

## 4. Tabel dan diagram (CPU, `port_5080/baselines/report_baselines.py`, file baru)
Output di `research_integration/port_5080/BASELINES/`:
- `baselines_per_domain.csv`: run_id, metode, benchmark, seed, OOD, korupsi, posisi domain, n, ACC, AUROC_energy,
  AUROC_native, H, runtime_sec, VRAM, config_hash, git_commit, status.
- `TABLE_BASELINES_5080.md` dan `.tex`:
  - Format IEEE seperti `paper_tables/TABLES_PACE_5080_paper.tex`: per OOD ACC/AUROC, lalu rata-rata ACC/AUROC/H.
  - Baris: semua baseline, lalu DOCO, DOCO+DINOv2, PACE, TRIADE (dari TABLES_PART2_5080, tidak dihitung ulang).
  - Tebal = terbaik, garis bawah = kedua.
  - Kolom IN-C dan LAION dipisah. Untuk seed 1 saja, beri tanda bahwa itu seed 1.
- Diagram (Matplotlib, PDF + PNG, label dan satuan jelas, tanpa dekorasi):
  - **B-F1** bar berkelompok ACC / AUROC / H per metode (IN-C dan LAION), dengan PACE dan TRIADE disorot.
  - **B-F2** H per korupsi (sumbu x = urutan 15 domain) untuk 5 baseline terkuat + DOCO + PACE + TRIADE (kurva kontinual).
  - **B-F3** heatmap metode × OOD untuk H.
  - **B-F4** H vs waktu per domain. Hanya dari run saat GPU kosong; run yang berbagi GPU ditandai dan tidak diplot.
- Uji berpasangan (deskriptif): PACE − baseline terkuat dan TRIADE − baseline terkuat, dengan CI bootstrap cluster per
  stream, seperti Part 5.

## 5. Antrean dan urutan
1. Mulai sekarang untuk pekerjaan CPU: audit §1, wrapper, gate DOCO-parity dijadwalkan.
2. Run GPU Bagian 6 masuk antrean **setelah GPU tier 1 Bagian 5 (E3, M0, E8 B1) selesai, sebelum tier 2 Bagian 5**.
   Alasannya, tabel baseline wajib untuk paper.
3. Urutan di dalam B1: source, tent, eata, sar, eatacome, sarcome, eataunient, ostta, dpcore, stamp, vida, cotta (yang
   murah dulu).

## 6. Laporan
Setelah §1–2: hasil audit (P1 per metode, STAMP, ViDA, source data), gate parity, estimasi biaya, dan PASS/BLOCKED per
metode. Setelah setiap tier: jumlah selesai/gagal/pending dan tabel sementara. Akhir: tabel md/tex, 4 diagram, CSV,
manifest, dan log. Push ke setup-5080.
