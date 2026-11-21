# Prompt for the 5080: closed-set CTTA, seed 1 arms (GPU; send only if you approve) (paste everything between the lines)

---

Hanya satu sesi yang boleh commit dan menjalankan GPU di 5080. Balas singkat dalam Bahasa Indonesia.
Cek `nvidia-smi` dulu: kalau ada job GPU lain, jangan dihentikan, laporkan dan tunggu.

0. `git pull origin main` (merge). Baca Amendment C1 di `research_integration/port_5080/PROTOCOL_CLOSED.md`.
   `source research_integration/port_5080/env_5080.sh`, lalu
   `export VRDD_P1_ROOT="$VRDD_WORK_ROOT/P1CLOSED/P1"; export VRDD_WORK_ROOT=/media/aisya/Data/DOCO_5080/work_closed`
   (urutan ini penting: P1 root diambil dari work root lama sebelum diganti).
   Pindahkan (jangan hapus) folder run yang tidak lengkap:
   `mkdir -p "$VRDD_WORK_ROOT/DOCO_SM/runs/_blocked" && mv "$VRDD_WORK_ROOT/DOCO_SM/runs/main/places365/A0/00_gaussian_noise" "$VRDD_WORK_ROOT/DOCO_SM/runs/_blocked/A0_00_config_identity_20261121"`
1. Gerbang parity A0 (seed 1, domain 0 saja):
   `bash research_integration/port_5080/run_stream_closed.sh places365 A0 1 main 0 0`
   Kalau gagal: berhenti, tempel 30 baris terakhir log `port_5080/logs/closed_main_places365_A0_s1_00.log`.
2. Kalau lolos, jalankan berurutan di background (satu job GPU), lalu tunggu selesai:
   ```
   nohup bash -c 'set -e
     python -B -m research_integration.port_5080.closed_source --output-root "$VRDD_WORK_ROOT/P1CLOSED_SOURCE"
     for arm in A0_ALL PO_LR PO_LR_ALL; do bash research_integration/port_5080/run_stream_closed.sh places365 $arm 1 main; done
   ' > research_integration/port_5080/logs/closed_seed1_chain.txt 2>&1 &
   ```
   (`P1CLOSED_SOURCE` ditulis di work root baru; perintah ini dijalankan setelah export di langkah 0.)
3. Laporkan: hasil gerbang A0; mean ACC Source dari `SOURCE_MANIFEST.json`; ACC per domain dan mean untuk A0_ALL, PO_LR,
   PO_LR_ALL (dari `run_state.json`/stdout `ARM ... OK`); waktu total dan peak VRAM. Jangan menafsirkan. Commit log dan
   ringkasan (tanpa npz/pt) ke `setup-5080` dan push. Seed 2-3 belum dijalankan.

---
