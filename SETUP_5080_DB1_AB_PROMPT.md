# Prompt for the 5080: DB1-DEV analysis A/B (CPU) + stage E4 (GPU) (paste everything between the lines)

---

Hanya sesi ini yang boleh commit dan menjalankan GPU di 5080. Balas singkat dalam Bahasa Indonesia.

0. `git pull origin main` (merge). Baca Amendment D1 dan D2 di `research_integration/dual_backbone/PROTOCOL_DB1_DEV.md`.
   `source research_integration/port_5080/env_5080.sh`. Cek `nvidia-smi`: kalau ada job GPU lain (termasuk dari sesi
   Claude lain), jangan dihentikan. Laporkan dan tunggu sampai GPU kosong sebelum langkah 2.
   Cek juga bahwa `"$VRDD_DATA_ROOT/ImageNet/train"` berisi 1000 folder kelas. Kalau tidak, laporkan dan lewati langkah 2-3.
1. Analisis A/B (CPU), sekarang:
   ```
   CUDA_VISIBLE_DEVICES= python -B -m research_integration.dual_backbone.db1_ab_complementarity --streams places365 ssb_hard \
     > research_integration/dual_backbone/DB1_AB_REPORT.txt 2>&1
   ```
2. E4 ekstraksi fitur (GPU, sekitar 1 jam), di background:
   ```
   nohup python -B -m research_integration.dual_backbone.db1_e4_knn extract --streams places365 ssb_hard \
     > research_integration/dual_backbone/e4_extract.log 2>&1 &
   ```
   Skrip ini mengecek sendiri bahwa logits sama dengan cache DB0. Kalau berhenti dengan pesan selisih, laporkan dan berhenti.
3. Setelah ekstraksi selesai (CPU):
   ```
   CUDA_VISIBLE_DEVICES= python -B -m research_integration.dual_backbone.db1_e4_knn analyze --streams places365 ssb_hard \
     > research_integration/dual_backbone/DB1_E4_REPORT.txt 2>&1
   ```
4. Tempelkan isi lengkap `DB1_AB_REPORT.txt` (segera setelah langkah 1) dan `DB1_E4_REPORT.txt` (setelah langkah 3), serta
   waktu ekstraksi dari `$DB0_OUT/E4_dinov2_l14/META.json`. Jangan menafsirkan hasilnya dan jangan menjalankan analisis tambahan.
5. Commit kedua laporan dan `DB1_AB_RESULTS.json` serta `DB1_E4_RESULTS.json` (disalin dari `$DB0_OUT` ke
   `research_integration/dual_backbone/`) ke `setup-5080`, lalu push. Jangan commit fitur atau logits.

---
