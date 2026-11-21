# Prompt for the 5080: unattended night chain (GPU authorised by the user, about 12 h) (paste everything between the lines)

---

Otorisasi pengguna (2026-11-21): rantai GPU tanpa pengawasan sekitar 12 jam: DCP S1 -> S2 -> (HANYA jika S2 GO) DCP full dev
(arm paired, shuffled, CLS-only, DOCO_DCP pada lr terpilih; Places365 + SSB-Hard; dev saja) -> closed-set seed 1 -> F1.
Tidak termasuk test streams, download baru, atau eksperimen lain. Gerbang frozen yang memutuskan; jangan mengubah ambang,
konfigurasi, upstream, atau protokol. Hanya satu sesi yang boleh commit/menjalankan GPU di 5080. Balas singkat dalam Bahasa Indonesia.

0. `git pull origin main` (merge). `source research_integration/port_5080/env_5080.sh` (work root OCTTA default).
   Cek prasyarat (laporkan yang hilang, tapi tetap jalankan rantai; blok yang prasyaratnya hilang akan gagal sendiri):
   PO_LR dan PO_LR_ALL COMPLETE untuk places365 dan ssb_hard (15 domain), cache DB0 dinov2_l14_lc kedua stream,
   `$VRDD_WORK_ROOT/P1CLOSED/P1_5080_MANIFEST_places365.json`, `$VRDD_DATA_ROOT/ImageNet/train` (1000 kelas).
   Tes CPU (harus tanpa FAILED): `CUDA_VISIBLE_DEVICES= python -B -m research_integration.dual_backbone.dcp_harness_test`
   dan `... dcp_unit_test`.
1. Jalankan rantai di background (menunggu sendiri sampai GPU kosong; job lain tidak dihentikan):
   `nohup bash research_integration/port_5080/night_chain.sh > research_integration/port_5080/logs/night_chain_stdout.txt 2>&1 &`
   Laporkan PID dan isi `logs/night_summary.txt` setelah S1 selesai (sekitar 10 menit setelah GPU kosong), lalu biarkan.
2. Saat rantai selesai (atau saat pengguna kembali), tempel: `logs/night_summary.txt`, `DCP_S1_REPORT.txt`, `DCP_S2_REPORT.txt`,
   `DCP_S2_FULL_REPORT.txt` dan `DCP_FULL_REPORT.txt` (kalau ada; dari FULL cukup blok di luar "per_domain"),
   ringkasan closed-set (gerbang A0, mean ACC Source / A0_ALL / PO_LR / PO_LR_ALL), dan `DB1_F1_REPORT.txt`. Jangan menafsirkan.
3. Simpan semua run (jangan hapus). Commit ke `setup-5080` dan push: semua laporan dan log di atas, plus untuk setiap arm
   DCP dan closed: `run_state.json`, `metrics.json`, `batches.csv`, `COMPLETE.json` (salin ke
   `research_integration/dual_backbone/dcp_runs/` atau `research_integration/port_5080/closed_runs/`). Jangan commit npz/pt.

---
