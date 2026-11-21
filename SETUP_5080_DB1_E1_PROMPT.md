# Prompt for the 5080: DB1-DEV stage E1 (CPU only) (paste everything between the lines)

---

Hanya sesi ini yang boleh commit di 5080. Balas singkat dalam Bahasa Indonesia. Jangan jalankan GPU apa pun.

1. `git pull origin main` (merge). Baca `research_integration/dual_backbone/PROTOCOL_DB1_DEV.md`.
2. `source research_integration/port_5080/env_5080.sh`, lalu jalankan di CPU:
   ```
   CUDA_VISIBLE_DEVICES= python -B -m research_integration.dual_backbone.db1_e1_fusion --streams places365 ssb_hard \
     > research_integration/dual_backbone/DB1_E1_REPORT.txt 2>&1
   ```
3. Tempelkan isi lengkap `DB1_E1_REPORT.txt`. Lalu jawab, sesuai aturan seleksi di protokol (H dev, deteksi online saja):
   - kombinasi terbaik untuk VRDD + dinov2_l14_lc, dan selisih H-nya terhadap `P50+ZRUN` dan `BASE+BASE`;
   - selisih (VRDD + kandidat) − (DOCO + kandidat) untuk ACC dan H, pada kombinasi terbaik yang sama;
   - apakah `ZRUN` (online) mendekati `RANK` (offline DB0).
4. Commit `DB1_E1_REPORT.txt` dan salin `$DB0_OUT/DB1_E1_RESULTS.json` ke `research_integration/dual_backbone/` ke branch
   `setup-5080`, lalu push. Tidak perlu menyentuh cifar_pilot.
5. Kalau GPU sedang dipakai cifar_chain.sh, laporkan berapa lama lagi selesainya. Jangan hentikan prosesnya.

---
