# Prompt 5080 (bagian 2): Tabel 2 LAION-C penuh di GPU + baris TRIADE (Tabel 1 dan 2) + efisiensi terukur

## LANJUTAN 2026-11-24 (setelah gate sanity Places365 FAIL): baca ini dulu
Pengguna memutuskan lanjut (amandemen L5 di PROTOCOL_LAION.md): gate sanity LAION hanya DILAPORKAN untuk keenam aliran;
gate harness bitwise dan gate DINO tetap memblokir. Langkah:
1. `git pull origin main`, `source research_integration/port_5080/env_5080.sh`.
2. Kembalikan output yang dipindah (identik, tidak perlu build ulang): pindahkan isi
   `~/DOCO_5080_rw/_blocked_rw/LAION_P1_places365_parityfail_20261124/` kembali ke `$VRDD_5080_ROOT/LAION_P1/` ke posisi
   semula (`P1/places365/` dan `P1_5080_MANIFEST_places365.json`). Cek manifest status COMPLETE.
3. Jalankan dengan flag:
   `LAION_SANITY_REPORT_ONLY=1 nohup bash research_integration/port_5080/part2_chain.sh gpu > research_integration/port_5080/logs/part2_gpu.out 2>&1 &`
4. Lanjut seperti langkah 2–3 di bawah (berhenti hanya pada FAILED/BLOCKED lain). Saat tabel, verdict gate tampil di atas Tabel 3.

Hanya sesi ini yang boleh commit dan menjalankan GPU di 5080. Balas singkat dalam Bahasa Indonesia.
Pengguna menempelkan prompt ini = izin GPU untuk tahap 2 di bawah. Tidak ada download dan tidak ada salin dataset.
SSD /mnt/data_recovery read-only: jangan remount, jangan ntfsfix, jangan menulis ke sana. Jangan menghentikan proses lain.
Jangan mengubah kode. Jika ada yang gagal: berhenti, tempel ekor log, pindahkan direktori gagal ke `$VRDD_5080_ROOT/_blocked_rw/`.
Jangan menghapus apa pun.

## Yang dipakai (jangan diubah)
- LAION-C = ImageNet-L (ImageNet-LAION-5K) × OOD-L (6 dataset `*-L-6k`), intensity 3, 6 korupsi (mosaic, vertical_lines,
  glitched, luminance, geometric_shapes, sticker), ID:OOD 1:1, batch 64, 9.984 citra/domain. Protokol
  `research_integration/laion_c/PROTOCOL_LAION.md` termasuk **amandemen L4** (port 5080, gate dibekukan sebelum run).
- Urutan sampel = daftar 3060 (`port_5080/p1_samples/laion_<stream>.npz`), preprocessing P1, harness frozen run_sm8, statistik
  source yang ditransport (A1), sama seperti Tabel 1.
- Arm: A0 seed 2–3, PO_LR seed 1–3, PO_LR_ALL seed 1–3 (tag `L_main`, `seed2_laion`, `seed3_laion`), DINOv2-L lc beku.
- ImageNet-C: tambahan PO_LR_ALL seed 1–3 untuk enam aliran (baris TRIADE di Tabel 1). Yang sudah COMPLETE dilewati.
- TRIADE = kelas dari PO_LR + skor energi PO_LR_ALL. K2 dan fusi DINO identik dengan Tabel 1.

## 1. Persiapan dan inventaris (CPU)
1. `git pull origin main` (merge ke setup-5080). `source research_integration/port_5080/env_5080.sh`.
2. Uji CPU: `python -B -m research_integration.port_5080.test_part2_cpu` → harus `T1+T2 PASS`, `T3 PASS`.
3. `bash research_integration/port_5080/part2_chain.sh inventory`
4. Tempel isi ringkas `research_integration/port_5080/PART2_INVENTORY.json` (tanpa daftar todo panjang). **BERHENTI** jika:
   ada `images_missing` > 0 (sebutkan folder `*-L-6k` mana yang tidak ada di `VRDD_DATA_ROOT`; jangan menyalin atau mengunduh,
   cukup laporkan apakah folder itu ada di lokasi lain di disk), `dino_dir_on_ssd` true, atau `free_gib` < `need_free_gib`.

## 2. GPU (background, perkiraan `gpu_hours_estimate`, kira-kira 20 jam: LAION ±10 jam, PO_LR_ALL ImageNet-C ±10 jam)
Pastikan GPU kosong (`nvidia-smi`), lalu:
```
nohup bash research_integration/port_5080/part2_chain.sh gpu > research_integration/port_5080/logs/part2_gpu.out 2>&1 &
```
Urutan: per aliran LAION: build_p1_laion → gate sanity lintas mesin (`laion_compare`, aturan A2) → (Places365 saja) smoke
paritas harness A0 3 batch → PO_LR/PO_LR_ALL/A0 seed 1–3 → logit DINO (gate ≥ 0,95 vs 3060). Lalu PO_LR_ALL ImageNet-C seed 1–3.
Progres: `research_integration/port_5080/logs/part2_chain.txt` dan `logs/pipeline.txt`. Resume-safe.
Jika `BLOCKED LAION P1 cross-machine parity`: berhenti dan tempel `logs/laion_parity_<stream>.txt`; jangan dilanjutkan.

## 3. Tabel (CPU) setelah `GPU COMPLETE`
```
bash research_integration/port_5080/part2_chain.sh tables
```
Tempel isi `research_integration/port_5080/TABLES_PART2_5080.md` (Tabel 1 + TRIADE, Tabel 2 LAION-C, uji berpasangan, Tabel 3,
Tabel 4 ablation, Tabel 5 efisiensi, baris parity). Commit `TABLES_PART2_5080.md`, `TABLES_PART2_5080.json`, `PART2_INVENTORY.json`,
`logs/part2_chain.txt`, `logs/laion_parity_*.json`, `TIMING.json` DINO LAION (salin ke `port_5080/part2_timing/`), dan
metrics.json/COMPLETE.json run baru (salin ke `port_5080/part2_runs/`, jangan npz/pt) ke `setup-5080`, push, berhenti.

## Belum termasuk
Kolom IN-A / IN-R / IN-Sketch / IN-L Tabel 3 (port closed-set dataset tersebut = bagian 3).
