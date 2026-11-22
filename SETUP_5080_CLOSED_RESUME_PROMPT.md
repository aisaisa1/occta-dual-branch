# Prompt for the 5080: resume closed-set s1-3 after Amendment C2 (same GPU authorisation of 2026-11-22) (paste between the lines)

---

Lanjutan otorisasi GPU closed-set seed 1-3 (2026-11-22). Bug harness A0_ALL sudah diperbaiki (PROTOCOL_CLOSED.md Amendment C2).
SSD /mnt/data_recovery tetap read-only. Jangan hapus apa pun. Satu job GPU. Balas singkat.

0. `cd /home/aisya/work/occta-dual-branch && git pull origin main`; `source research_integration/port_5080/env_5080.sh`.
   Pastikan `grep -n "PROTOCOL_CLOSED C2" research_integration/strong_method/run_sm8.py` ada, dan nvidia-smi tanpa job GPU lain.
1. Pindahkan (jangan hapus) folder domain A0_ALL yang tidak punya COMPLETE.json:
   `D=$VRDD_5080_ROOT/work_closed/DOCO_SM/runs; mkdir -p $D/_blocked; for d in $D/main/places365/A0_ALL/*; do [ -f $d/COMPLETE.json ] || mv $d $D/_blocked/A0_ALL_s1_$(basename $d)_paritybug; done`
2. `nohup bash research_integration/port_5080/closed_s123.sh > research_integration/port_5080/logs/closed_s123_resume.txt 2>&1 &`
3. Setelah selesai: `python -B -m research_integration.port_5080.closed_analyze > research_integration/port_5080/CLOSED_REPORT.txt`;
   tempel lengkap CLOSED_REPORT.txt dan logs/closed_s123_summary.txt. Kalau FAILED: grep -n "Error\|BLOCKED\|Traceback" -A3 dari
   log domain itu.
4. Commit ke setup-5080 dan push (sama seperti sebelumnya; jangan commit npz/pt).

---
