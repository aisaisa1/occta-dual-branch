# Prompt Bagian 3 (RTX 5080): kolom closed-set IN-A, IN-R, IN-Sketch, IN-L untuk Tabel 3

Tujuan: mengisi Tabel 3 (accuracy closed-set) untuk kolom IN-A, IN-R, IN-Sketch dan IN-L, plus Avg., dengan harness dan
mesin yang sama seperti Bagian 1 dan 2. Kolom IN-C sudah ada dan tidak dijalankan ulang.

Baris yang dibutuhkan: DOCO+P1, DINOv2-L, F, F+K2, DOCO+DINOv2, F+DINOv2, F+K2+DINOv2 (= PACE). Di closed-set TRIADE = F,
karena cabang deteksi tidak dipakai, jadi tidak ada arm _ALL.

**Izin GPU:** prompt ini adalah izin GPU eksplisit, hanya untuk Bagian 3. Satu job GPU pada satu waktu. Sebelum mulai, cek
`nvidia-smi`. Kalau ada proses lain di GPU, jangan dimatikan: tunggu, lalu laporkan.

## Aturan tetap (sama seperti Bagian 1–2)
- Jangan ubah DOCO upstream atau file yang frozen/hash-pinned (run_sm8.py, octta_*.py, closed_lists.py, build_p1_closed.py,
  run_sm_closed.py, dll.). Kalau butuh perilaku baru, buat file pembungkus baru.
- Label hanya untuk evaluasi offline.
- Tidak ada unduhan tanpa izin. Kalau dataset belum ada, berhenti dan laporkan.
- SSD /mnt/data_recovery read-only: jangan di-remount, jangan ntfsfix, jangan ditulis. Semua output ke disk lokal
  (VRDD_5080_ROOT).
- Jangan menghapus apa pun. Direktori run yang gagal atau terblokir dipindah ke `runs/_blocked_rw`.
- Threshold dan gate di bawah dikunci sebelum ada run. Jangan diubah setelah melihat hasil. Kalau ada gate yang gagal,
  berhenti, tulis amandemen (apa yang terlihat, penyebab, perbaikan) **sebelum** run berikutnya, lalu laporkan.
- Angka 5080 tidak dicampur dengan angka 3060 dalam satu tabel.
- Commit ke branch setup-5080. Jangan ikutkan file npz/pt. Semua file harus LF: cek `grep -c $'\r'` sebelum commit.
  Akhiri pesan commit dengan:
  `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`

## Tahap 0: persiapan (CPU, tanpa GPU)
1. `git fetch occta && git merge occta/main`. Lalu `git checkout occta/main -- research_integration/port_5080/part2_chain.sh`:
   salinan di setup-5080 masih CRLF, sedangkan main sudah LF.
2. Audit dataset di bawah `/media/aisya/Data/Dual Branch/data`, hanya baca. Untuk setiap item, laporkan path, jumlah file
   dan jumlah kelas:
   - `ImageNet-A/imagenet-a`: diharapkan 200 kelas, 7.500 citra.
   - `ImageNet-R/imagenet-r`: diharapkan 200 kelas, 30.000 citra.
   - `ImageNet-Sketch/sketch`: entri yang ada di `imagenet/robustbench/data/sketchPath_no_labels_validated.txt`.
   - LAION-C ID, untuk IN-L: severity/intensity 3, keenam korupsi ORDER_1 (mosaic, vertical_lines, glitched, luminance,
     geometric_shapes, sticker). Ini direktori ID yang sama dengan yang dipakai Bagian 2.

   Kalau ada yang kurang, berhenti di sini. Jangan mengunduh apa pun.

## Definisi native (sumber: closed_imgnetCLASR.sh, octta_closed_main.py, octta_data_closed.py)
- **IN-A / IN-R / IN-Sketch:**
  - Satu domain per dataset; model di-reset sebelum domain itu.
  - NUM_EX 5000 diambil dari `_subset_dataset`, yaitu `np.random.RandomState(RNG_SEED=1).shuffle`.
  - DataLoader: batch 64, shuffle=True, generator seed 1, **drop_last=False**. Jadi 78×64 + 1×8 = 5.000 sampel dalam
    79 batch.
  - Prediksi argmax atas 1000 kelas, tanpa mask 200 kelas. Ini perilaku native; jangan ditambah mask.
  - IN-A dan IN-R memakai `_build_original_index_imagefolder`.
- **IN-L:**
  - `load_imagenetl_with_ood` dengan DATASET laion-c, ID_BENCHMARK laion_c, NUM_OOD_SAMPLES 0, NUM_EX 5000, severity 3,
    ORDER_1.
  - Enam domain kontinu; reset hanya sebelum domain pertama.
  - drop_last mengikuti loader native. Catat jumlah batch per domain.
- **Metrik:** ACC pada sampel known. Tidak ada AUROC atau H.
- **Seed 2–3:** daftar sampel sama dengan seed 1. Yang berbeda hanya replikasi trajektori harness (inisialisasi prompt),
  seperti IN-C closed di Bagian 1.

## Tahap 1: daftar sampel dan gate urutan (CPU)
Buat `research_integration/port_5080/closed_lists_p3.py` sebagai file baru. Pola mengikuti closed_lists.py, tapi
closed_lists.py sendiri tidak disentuh.
- `build` menulis `p1_samples/closed_{imagenet_a,imagenet_r,imagenet_sketch,imagenet_l}.npz`. Formatnya kunci
  `<NN_domain>__paths|__labels|__batch_idx`. Untuk IN-A/R/Sketch, nama domainnya `00_<dataset>`.
- `verify` memanggil loader native itu sendiri, in-process, dengan num_workers=0 dan item diganti indeks, lalu
  membandingkan urutannya.
- **Gate 1:** `native_order_equal` harus true untuk keempat dataset (IN-L: keenam domain). Jumlah sampel dan jumlah batch
  harus cocok dengan definisi native. Kalau gagal: berhenti.

## Tahap 2: run GPU
Dijalankan berurutan, resume-safe, dengan log di `logs/part3_chain.txt`. Buat `part3_chain.sh` sebagai file baru (LF).
Polanya seperti closed_s123.sh, dengan root kerja `$VRDD_5080_ROOT/work_closed_p3`. Tolak root di /mnt/data_recovery dan
cek bahwa root bisa ditulis.

1. **Cache P1 closed (= DOCO+P1 seed 1)** per dataset. Pakai pembungkus baru yang memanggil build_p1_closed untuk daftar
   baru. Gate jumlah: 5.000 known, 0 unknown, jumlah batch sesuai Gate 1.
   **Gate 2 (smoke):** `--smoke-domains 1` untuk IN-A selesai, dan logits domain 0 dari build penuh identik (sha256)
   dengan smoke.
2. **Source** (tanpa adaptasi, inferensi saja) per dataset, sebagai pembanding sanity.
3. **Harness A0 seed 1, domain 0 tiap dataset.** **Gate 3:** parity bitwise terhadap cache P1 (gate yang sudah ada di
   run_sm8 lewat run_sm_closed.py). Gate ini berlaku khusus untuk batch terakhir yang hanya berisi 8 sampel. Kalau harness
   menganggap batch selalu 64 dan gagal, berhenti, tulis amandemen, laporkan. Jangan memotong batch itu diam-diam.
4. **Arm adaptasi:**
   - seed 1: PO_LR
   - seed 2 dan 3: A0, lalu PO_LR (tag seed2/seed3)

   Untuk setiap dataset: IN-A, IN-R, IN-Sketch, IN-L.
5. **DINOv2-L lc beku** dengan `dino_list_infer.py` pada keempat daftar, dari hub cache lokal saja. IN-L memakai prefix
   LAION seperti di Bagian 2. Simpan TIMING.json.

Perkiraan biaya: domain 5.000 citra butuh sekitar 1 menit per arm. Satu seed = (3 + 6 domain) × 2 arm ≈ 18 menit. Tiga
seed plus Source, DINOv2 dan gate: sekitar 1,5–2 jam.

## Tahap 3: tabel (CPU)
Buat `tables_part3.py` sebagai file baru. Logikanya mengimpor fungsi dari tables_part2.py; tables_part2.py tidak
diubah. Output: `TABLES_PART3_5080.md` dan `.json`.

- **K2:** objek K2 dan konstanta source yang sama (EMA 0.9, head W/b, source_stats). Untuk IN-L, K2 dibawa lintas enam
  domain. Untuk IN-A/R/Sketch, satu domain dengan K2 baru. Batch 8 terakhir diproses biasa.
- **Fusi kelas:** `(logsm K2(ViT) + logsm DINO) / 2`, persis seperti Bagian 2.
- **Isi Tabel 3:** kolom IN-C, IN-A, IN-R, IN-Sketch, IN-L, Avg. Avg. = rata-rata lima kolom. Setiap sel = rata-rata
  domain per seed, lalu rata-rata 3 seed. Tambahkan juga std antar-seed di JSON.
- **Gate 4 (parity):** kolom IN-C harus identik dengan TABLES_PART2_5080 (max |selisih| = 0.0000).
- **Sanity (hanya dilaporkan):** DOCO+P1 dibanding Source per dataset. Laporkan juga uji berpasangan per seed untuk
  PACE − DOCO+DINOv2 dan PACE − DOCO+P1 per kolom. Unitnya hanya 3 seed × domain, jadi p-value hanya deskriptif.

## Laporan akhir
Formatnya seperti Bagian 2:
- Hasil audit dataset, Gate 1–4, tabel lengkap, dan sanity.
- Waktu mulai/selesai GPU, puncak VRAM, dan amandemen (kalau ada).
- Daftar file yang di-commit: md/json tabel, inventory, log chain, TIMING.json DINOv2, serta metrics.json dan
  COMPLETE.json per run. Tanpa npz/pt.
- Push ke setup-5080, lalu berhenti. GPU dibiarkan kosong.
