# Prompt 5080: SM11 screen (PROTOCOL_SM11, frozen 2026-11-23). GPU authorised by user 2026-11-23 for this screen only.

Hanya sesi ini yang boleh commit dan menjalankan GPU di 5080. Balas singkat dalam Bahasa Indonesia.

## 0. Persiapan (CPU)
1. `git pull origin main` (merge ke setup-5080). Baca `research_integration/strong_method/PROTOCOL_SM11.md`.
2. `source research_integration/port_5080/env_5080.sh`.
3. Cek `grep -c run_sm11 research_integration/port_5080/run_sm_linux.py` >= 1.
4. Unit test CPU (opsional jika checkpoint ada di path yang sama):
   `CUDA_VISIBLE_DEVICES=-1 python -B -m research_integration.strong_method.sm11_unit_test` -> harus `ALL PASS`.
   Jika checkpoint tidak ditemukan: catat dan lanjut (gate parity batch-0 di harness tetap berlaku).
5. Pastikan run referensi ada: `$VRDD_WORK_ROOT/DOCO_SM/runs/main/places365/{PO_LR,PO_LR_ALL}/` masing-masing 15 COMPLETE.json.
   Jika tidak: BERHENTI dan laporkan.
6. Pastikan GPU kosong (`nvidia-smi`). Jangan menghentikan proses lain.

## 1. Jalankan (background, ~2 jam: 2 arm x 15 domain)
```
nohup bash research_integration/port_5080/sm11_screen.sh > research_integration/port_5080/logs/sm11_screen.out 2>&1 &
```
Progres: `research_integration/port_5080/logs/sm11_chain.txt` dan `logs/pipeline.txt`.

## 2. Setelah `SM11 COMPLETE`
Laporkan dari `research_integration/strong_method/SM11_REPORT.json`:
- PO_LR mean ACC; untuk PO_LR_LN3 dan PO_LR_LN4: mean ACC, dacc_mean, domains_up/15, min_dacc, collapse, ln_drift_end
  (domain 0, 7, 14), runtime_s_mean, peak_gib;
- `selected`, `PASS`;
- VRDD_paired (ACC/AUROC/H) arm terpilih vs VRDD_ref_paired.
Commit `SM11_REPORT.json`, `logs/sm11_chain.txt`, dan metrics.json/COMPLETE.json run SM11 (jangan npz/pt) ke `setup-5080`, push, berhenti.

Jika ada FAILED/BLOCKED: berhenti, tempel ekor log domain yang gagal dan `run_state.json` (failure), jangan perbaiki
kode harness sendiri. Jangan menghapus apa pun; direktori gagal dipindah ke `$VRDD_WORK_ROOT/_blocked_rw/`.
