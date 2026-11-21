# Prompt for the 5080: DB1 stage F1 (frozen feature-complementarity probes) (GPU; send only if you approve) (paste between the lines)

---

Hanya satu sesi yang boleh commit dan menjalankan GPU di 5080. Balas singkat dalam Bahasa Indonesia.
Jangan pernah menjalankan dua job GPU bersamaan: kalau rantai closed-set (`closed_seed1_chain`) atau job lain masih jalan, tunggu.

0. `git pull origin main` (merge). Baca Amendment F1-A di `research_integration/dual_backbone/AUDIT_FEATURE_FUSION.md`.
   `source research_integration/port_5080/env_5080.sh` (VRDD_WORK_ROOT dan VRDD_P1_ROOT kembali ke nilai default OCTTA).
   Cek bahwa `"$VRDD_DATA_ROOT/ImageNet/train"` punya 1000 kelas dan tiap kelas >= 70 gambar.
1. Ekstraksi (GPU, sekitar 1,5 jam), di background setelah GPU kosong:
   ```
   nohup bash -c 'while pgrep -f "run_sm_closed|closed_source|db1_e4_knn|run_sm_linux" >/dev/null; do sleep 60; done
     python -B -m research_integration.dual_backbone.f1_extract --streams places365 ssb_hard' \
     > research_integration/dual_backbone/f1_extract.log 2>&1 &
   ```
   Skrip berhenti sendiri kalau parity head ViT/DINO atau selisih dengan cache DB0 gagal. Kalau berhenti, laporkan dan stop.
2. Setelah selesai, probe (CPU):
   ```
   CUDA_VISIBLE_DEVICES= nice -n 10 python -B -m research_integration.dual_backbone.f1_probe --streams places365 ssb_hard \
     > research_integration/dual_backbone/DB1_F1_REPORT.txt 2>&1
   ```
3. Tempelkan isi lengkap `DB1_F1_REPORT.txt` dan `$DB0_OUT/F1/META.json`. Jangan menafsirkan. Commit laporan dan
   `DB1_F1_RESULTS.json` (tanpa fitur) ke `setup-5080`, lalu push.

---
