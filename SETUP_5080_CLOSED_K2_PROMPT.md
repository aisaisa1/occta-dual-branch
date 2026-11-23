# Prompt 5080: Tabel 3 closed-set + baris K2 (CPU SAJA, tanpa GPU)

Balas singkat dalam Bahasa Indonesia. **Jangan memakai GPU** (jalankan dengan `CUDA_VISIBLE_DEVICES=`). Tidak ada run baru.

1. `git pull origin main` (merge ke setup-5080). `source research_integration/port_5080/env_5080.sh`.
2. Pastikan env sama seperti saat `closed_analyze` dijalankan (VRDD_5080_ROOT / VRDD_P1_CLOSED). Pastikan output closed-set ada: `$VRDD_5080_ROOT/work_closed/DOCO_SM/runs/{main,seed2,seed3}/places365/{A0,A0_ALL,PO_LR,PO_LR_ALL}/`
   (A0 seed 1 dari cache P1 closed), masing-masing 15 domain dengan `outputs.npz`. Jika ada yang hilang: BERHENTI, laporkan path-nya.
3. Jalankan:
   ```
   CUDA_VISIBLE_DEVICES= python -B -m research_integration.port_5080.closed_k2 > research_integration/port_5080/CLOSED_K2_REPORT.md
   ```
4. Tempel isi `CLOSED_K2_REPORT.md`. Commit `CLOSED_K2_REPORT.md` dan `CLOSED_K2_REPORT.json` ke `setup-5080`, push, berhenti.
   Jika error: berhenti dan tempel traceback; jangan ubah kode. Jangan menghapus apa pun.
