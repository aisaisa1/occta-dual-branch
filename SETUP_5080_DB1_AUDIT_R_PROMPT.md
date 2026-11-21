# Prompt for the 5080: audit R + E3 diagnostic (CPU only, read-only) (paste everything between the lines)

---

Hanya sesi yang menjalankan rantai E3 yang boleh commit di 5080. Balas singkat dalam Bahasa Indonesia.
Hanya CPU. Jangan menjalankan GPU, jangan menyentuh test streams, jangan mengubah protokol.

0. `git pull origin main` (merge). `source research_integration/port_5080/env_5080.sh`.
1. ```
   CUDA_VISIBLE_DEVICES= nice -n 10 python -B -m research_integration.dual_backbone.db1_rejected_audit --streams places365 ssb_hard \
     > research_integration/dual_backbone/DB1_REJECTED_AUDIT.txt 2>&1
   CUDA_VISIBLE_DEVICES= nice -n 10 python -B -m research_integration.dual_backbone.db1_e3_diag --streams places365 ssb_hard \
     > research_integration/dual_backbone/DB1_E3_DIAG.txt 2>&1
   ```
2. Tempelkan isi lengkap `DB1_REJECTED_AUDIT.txt` dan `DB1_E3_DIAG.txt`. Jangan menafsirkan hasilnya.
3. Salin `$DB0_OUT/DB1_REJECTED_AUDIT.json` dan `$DB0_OUT/DB1_E3_DIAG.json` ke `research_integration/dual_backbone/`,
   lalu commit dan push ke `setup-5080`.

---
