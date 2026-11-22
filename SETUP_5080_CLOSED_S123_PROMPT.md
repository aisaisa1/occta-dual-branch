# Prompt for the 5080: closed-set ImageNet-C seeds 1-3 (GPU authorised by the user on 2026-11-22) (paste between the lines)

---

Otorisasi pengguna (2026-11-22): GPU untuk **closed-set ImageNet-C seed 1-3** (PROTOCOL_CLOSED.md + Amendment C1), sekitar 3-4 jam. Tidak
termasuk eksperimen lain, test stream OCTTA, atau download (DINO tidak dipakai di sini). SSD /mnt/data_recovery tetap read-only.
Jangan hapus apa pun. Satu job GPU. Balas singkat, jangan menafsirkan.

0. `cd /home/aisya/work/occta-dual-branch && git pull origin main`; `source research_integration/port_5080/env_5080.sh` (env
   overlay). Cek `$VRDD_WORK_ROOT/P1CLOSED/P1/places365/domains` berisi 15 domain dan `$VRDD_WORK_ROOT/P1CLOSED/BUILD_MANIFEST*`
   atau manifest build ada (laporkan nama file manifest). Cek juga `$VRDD_5080_ROOT` bukan di /mnt/data_recovery dan bisa
   ditulis, dan `nvidia-smi` tidak menunjukkan job GPU lain. Kalau salah satu gagal: laporkan dan berhenti.
1. `nohup bash research_integration/port_5080/closed_s123.sh > research_integration/port_5080/logs/closed_s123.txt 2>&1 &`
   (gerbang A0 seed 1 domain 0 bitwise dulu; gagal = berhenti).
2. Setelah selesai: `python -B -m research_integration.port_5080.closed_analyze > research_integration/port_5080/CLOSED_REPORT.txt`.
   Tempel lengkap `CLOSED_REPORT.txt` dan `logs/closed_s123_summary.txt`. Kalau ada FAILED: baris error (grep -n
   "Error\|BLOCKED\|Traceback" -A3) dari log domain itu.
3. Commit ke `setup-5080` dan push: CLOSED_REPORT.txt, closed_s123_summary.txt (git add -f), dan metrics.json + COMPLETE.json per
   arm/seed/domain (ke research_integration/port_5080/closed_runs/<tag>/<arm>/<domain>/). Jangan commit npz/pt.

---
