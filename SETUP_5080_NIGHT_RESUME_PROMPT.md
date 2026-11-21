# Prompt for the 5080: resume the night chain after a restart (same authorisation as the night chain) (paste between the lines)

---

5080 sempat restart, rantai semalam (`night_chain.sh`) terputus. Otorisasi pengguna tetap sama dengan rantai semalam
(DCP S1 -> S2 -> full dev hanya kalau S2 GO -> closed-set seed 1 -> F1). Tidak ada eksperimen baru, test stream, atau
download. Jangan hapus apa pun. Satu job GPU saja. Balas singkat dalam Bahasa Indonesia, jangan menafsirkan hasil.

0. Laporkan dulu (sebelum apa pun): `uptime`, `nvidia-smi`, `pgrep -af "night_chain|run_sm_linux|run_sm_closed|f1_extract"`,
   isi `research_integration/port_5080/logs/night_summary.txt` (kalau ada), 30 baris terakhir
   `research_integration/port_5080/logs/pipeline.txt`, dan `git status --short | head -40`.
   Kalau rantai ternyata MASIH jalan (proses ada): jangan lakukan apa-apa lagi, cukup laporkan.
1. `git pull origin main` (merge). `source research_integration/port_5080/env_5080.sh`.
2. Jalankan (pakai nohup, supaya tetap jalan walau sesi ditutup):
   ```
   nohup bash research_integration/port_5080/night_resume.sh > research_integration/port_5080/logs/night_resume.txt 2>&1 &
   ```
   Skrip ini memindahkan folder domain yang tidak lengkap (tanpa COMPLETE.json) ke `_interrupted_<waktu>` (tidak dihapus),
   lalu melanjutkan `night_chain.sh`; domain yang sudah COMPLETE dilewati.
3. Setelah 2 menit, tempel isi `logs/night_resume.txt` dan `logs/night_summary.txt`.
4. Commit ke `setup-5080` dan push laporan yang sudah ada sejauh ini (DCP_S1_REPORT.txt, DCP_S2_REPORT.txt, night_summary.txt,
   night_resume.txt). Jangan commit npz/pt.

---
