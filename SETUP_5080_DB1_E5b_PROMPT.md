# Prompt for the 5080: DB1-DEV stage E5, audited version (CPU only) (paste everything between the lines)

---

Hanya sesi yang menjalankan rantai E3 yang boleh commit di 5080. Balas singkat dalam Bahasa Indonesia.
E5 hanya memakai CPU, jadi boleh jalan bersamaan dengan rantai E3 di GPU. Jangan sentuh rantai E3.

0. Kalau E5 versi pertama (prompt sebelumnya) masih berjalan, biarkan selesai. Setelah selesai, ganti nama laporannya
   menjadi `research_integration/dual_backbone/DB1_E5_REPORT_v1.txt` dan `$DB0_OUT/DB1_E5_RESULTS.json` menjadi
   `DB1_E5_RESULTS_v1.json`. Lalu `git pull origin main` (merge) dan baca Amendment D3a di `PROTOCOL_DB1_DEV.md`.
1. `source research_integration/port_5080/env_5080.sh`, lalu jalankan:
   ```
   CUDA_VISIBLE_DEVICES= nice -n 10 python -B -m research_integration.dual_backbone.db1_e5_graph --streams places365 ssb_hard \
     > research_integration/dual_backbone/DB1_E5_REPORT.txt 2>&1
   ```
2. Tempelkan isi lengkap `DB1_E5_REPORT.txt` (dan `_v1` kalau ada) beserta waktu jalannya. Jangan menafsirkan hasilnya dan
   jangan mengubah setelan.
3. Salin JSON hasilnya ke `research_integration/dual_backbone/`, lalu commit laporan dan JSON ke `setup-5080` dan push.

---
