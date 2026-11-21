# Prompt for the 5080: DCP S1 -> S2 only, data SSD read-only (GPU authorised for S1 and S2 only) (paste between the lines)

---

Otorisasi pengguna: GPU hanya untuk **DCP S1 lalu S2** (sekitar 40 menit). BUKAN full dev, closed-set, F1, test stream, atau
download. SSD data (/mnt/data_recovery) read-only: JANGAN remount, JANGAN ntfsfix, JANGAN menulis ke sana. Jangan hapus apa pun.
Balas singkat dalam Bahasa Indonesia, jangan menafsirkan hasil.

0. `cd /home/aisya/work/occta-dual-branch && git pull origin main` (merge). `df -h $HOME` harus menunjukkan >= 20 GB kosong;
   kalau tidak, laporkan dan berhenti.
1. Buat overlay tulis (tidak menyalin data, hanya symlink ke hasil lama + folder baru untuk output):
   ```
   python -B -m research_integration.port_5080.rw_overlay --src /mnt/data_recovery/DOCO_5080 --dst $HOME/DOCO_5080_rw
   ```
2. Simpan env lama sebagai `research_integration/port_5080/env_5080.sh.ssd_bak`, lalu ubah `env_5080.sh` (variabel lain tetap):
   ```
   export VRDD_DATA_ROOT="/mnt/data_recovery/Dual Branch/data"
   export VRDD_P1_ROOT="/mnt/data_recovery/DOCO_5080/P1CACHE/P1"
   export VRDD_5080_ROOT="$HOME/DOCO_5080_rw"
   export VRDD_WORK_ROOT="$HOME/DOCO_5080_rw/work"
   export DB0_OUT="$HOME/DOCO_5080_rw/DB0"
   export DB1_CAND_ROOT="/mnt/data_recovery/DOCO_5080/DB0/dinov2_l14_lc"
   ```
   `source research_integration/port_5080/env_5080.sh`. Cek ada (lewat symlink, COMPLETE):
   `$VRDD_WORK_ROOT/DOCO_SM/runs/main/places365/PO_LR/00_gaussian_noise/COMPLETE.json`, `.../PO_LR/01_shot_noise/COMPLETE.json`,
   `$DB1_CAND_ROOT/places365/00_gaussian_noise.npz` dan `01_shot_noise.npz`. Kalau ada yang tidak ada: laporkan dan berhenti.
   Tes CPU (harus tanpa FAILED): `CUDA_VISIBLE_DEVICES=-1 python -B -m research_integration.dual_backbone.dcp_harness_test`.
3. Jalankan (nohup, tetap jalan walau sesi/remote ditutup):
   ```
   nohup bash -c 'bash research_integration/port_5080/dcp_s1.sh && bash research_integration/port_5080/dcp_s2.sh' \
     > research_integration/port_5080/logs/dcp_smoke_chain.txt 2>&1 &
   ```
4. Setelah selesai, laporkan: `research_integration/dual_backbone/DCP_S1_REPORT.txt`, `DCP_S2_REPORT.txt`, dan (hanya kalau GO)
   `DCP_S2_FULL_REPORT.txt`, semuanya lengkap; plus `logs/dcp_smoke_chain.txt`. Kalau S1 FAILED: tempel juga 60 baris terakhir
   log arm PO_LR_DCPF domain 0 (`research_integration/port_5080/logs/main_places365_PO_LR_DCPF_s1_00.log`).
5. Commit ke `setup-5080` dan push: ketiga laporan, `dcp_smoke_chain.txt` (git add -f), `$HOME/DOCO_5080_rw/OVERLAY_MANIFEST.json`
   (salin ke research_integration/port_5080/), dan per arm DCP: run_state.json, metrics.json, batches.csv, COMPLETE.json (salin ke
   research_integration/dual_backbone/dcp_smoke_runs/<arm>/<domain>/). Jangan commit npz/pt.

---
