# Prompt for the 5080: DB1-DEV stage E5 (CPU only) (paste everything between the lines)

---

Hanya sesi yang menjalankan rantai E3 yang boleh commit di 5080. Balas singkat dalam Bahasa Indonesia.
E5 hanya memakai CPU, jadi boleh jalan bersamaan dengan rantai E3 di GPU. Jangan sentuh rantai E3.

0. `git pull origin main` (merge). Baca Amendment D3 di `research_integration/dual_backbone/PROTOCOL_DB1_DEV.md`.
   `source research_integration/port_5080/env_5080.sh`. Pastikan `$DB0_OUT/E4_dinov2_l14/places365` dan `ssb_hard`
   masing-masing berisi 15 file domain.
1. Jalankan:
   ```
   CUDA_VISIBLE_DEVICES= nice -n 10 python -B -m research_integration.dual_backbone.db1_e5_graph --streams places365 ssb_hard \
     > research_integration/dual_backbone/DB1_E5_REPORT.txt 2>&1
   ```
2. Tempelkan isi lengkap `DB1_E5_REPORT.txt` beserta waktu jalannya. Jangan menafsirkan hasilnya dan jangan mengubah setelan.
3. Salin `$DB0_OUT/DB1_E5_RESULTS.json` ke `research_integration/dual_backbone/`, lalu commit laporan dan JSON-nya ke `setup-5080` dan push.

---
