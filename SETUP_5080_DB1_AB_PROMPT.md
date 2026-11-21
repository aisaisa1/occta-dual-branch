# Prompt for the 5080: DB1-DEV analysis A/B (CPU only) (paste everything between the lines)

---

Hanya sesi ini yang boleh commit di 5080. Balas singkat dalam Bahasa Indonesia. Jangan jalankan GPU apa pun.

1. `git pull origin main` (merge). Baca Amendment D1 di `research_integration/dual_backbone/PROTOCOL_DB1_DEV.md`.
2. `source research_integration/port_5080/env_5080.sh`, lalu jalankan:
   ```
   CUDA_VISIBLE_DEVICES= python -B -m research_integration.dual_backbone.db1_ab_complementarity --streams places365 ssb_hard \
     > research_integration/dual_backbone/DB1_AB_REPORT.txt 2>&1
   ```
3. Tempelkan isi lengkap `DB1_AB_REPORT.txt`. Jangan menafsirkan hasilnya dan jangan menjalankan analisis tambahan.
4. Commit `DB1_AB_REPORT.txt` dan `$DB0_OUT/DB1_AB_RESULTS.json` (salin ke `research_integration/dual_backbone/`) ke
   `setup-5080`, lalu push.

---
