# Prompt for the 5080: DB1-E3 co-adaptation screen (GPU, automatic after E4) (paste everything between the lines)

---

Hanya sesi ini yang boleh commit dan menjalankan GPU di 5080. Balas singkat dalam Bahasa Indonesia.

0. `git pull origin main` (merge). Baca `research_integration/dual_backbone/PROTOCOL_DB1_E3.md` dan
   `research_integration/dual_backbone/chain_e3.sh`. `source research_integration/port_5080/env_5080.sh`.
1. Jalankan rantai E3 sekarang. Rantai ini menunggu sendiri sampai ekstraksi E4 dan job GPU lain selesai:
   ```
   nohup bash research_integration/dual_backbone/chain_e3.sh > research_integration/dual_backbone/chain_e3.log 2>&1 &
   ```
   Urutannya: PO_LR_XD10 lalu PO_LR_XD05, masing-masing di places365 dan ssb_hard, seed 1, tag main (harness `run_xd`),
   lalu `db1_e3_analyze`. Perkiraan sekitar 3 jam setelah GPU kosong.
2. Sementara itu, selesaikan E4 sesuai SETUP_5080_DB1_AB_PROMPT.md (langkah 3-5), kalau belum.
3. Begitu domain 00 PO_LR_XD10 places365 selesai, laporkan `xd_summary` dari run_state.json (mean_selected,
   mean_admitted, label_flip_rate) dan ACC domain 00 dibanding PO_LR main domain 00.
4. Begitu rantai selesai, tempelkan isi lengkap `DB1_E3_REPORT.txt` dan `chain_e3.txt`. Jangan menafsirkan hasilnya.
   Commit kedua file dan `$DB0_OUT/DB1_E3_RESULTS.json` (disalin ke `research_integration/dual_backbone/`) ke `setup-5080`,
   lalu push. Kalau ada FAILED: berhenti, laporkan log-nya, dan jangan memperbaiki kode harness sendiri.

---
