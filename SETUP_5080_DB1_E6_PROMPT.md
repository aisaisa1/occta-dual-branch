# Prompt for the 5080: DB1-DEV stage E6, CN-TSR (CPU only) (paste everything between the lines)

---

Hanya satu sesi yang boleh commit di 5080. Balas singkat dalam Bahasa Indonesia. Hanya CPU: jangan menjalankan GPU,
jangan menyentuh test streams, jangan mengubah protokol atau setelan.

0. `git pull origin main` (merge). Baca Amendment D4 di `research_integration/dual_backbone/PROTOCOL_DB1_DEV.md`.
   `source research_integration/port_5080/env_5080.sh`. Pastikan `$DB0_OUT/E4_dinov2_l14/bank.npz` ada.
1. ```
   CUDA_VISIBLE_DEVICES= nice -n 10 python -B -m research_integration.dual_backbone.db1_e6_tsr --streams places365 ssb_hard \
     > research_integration/dual_backbone/DB1_E6_REPORT.txt 2>&1
   ```
2. Tempelkan isi lengkap `DB1_E6_REPORT.txt` dan waktu jalannya. Jangan menafsirkan hasilnya.
3. Salin `$DB0_OUT/DB1_E6_RESULTS.json` ke `research_integration/dual_backbone/`, lalu commit dan push ke `setup-5080`.

---
