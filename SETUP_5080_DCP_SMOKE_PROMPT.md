# Prompt for the 5080: DCP smoke S1 then S2 (GPU; send only if you approve) (paste everything between the lines)

---

Hanya satu sesi yang boleh commit dan menjalankan GPU di 5080. Balas singkat dalam Bahasa Indonesia.
Jangan pernah menjalankan dua job GPU bersamaan; kalau ada job lain (closed-set, F1, dll.), tunggu sampai selesai.

0. `git pull origin main` (merge). Baca `research_integration/dual_backbone/AUDIT_DCP.md` (bagian 7 dan Implementation I1).
   `source research_integration/port_5080/env_5080.sh` (work root OCTTA default, BUKAN work_closed).
   Pastikan ada: `$VRDD_WORK_ROOT/DOCO_SM/runs/main/places365/PO_LR/00_gaussian_noise` dan `01_shot_noise` (COMPLETE),
   dan `/media/aisya/Data/DOCO_5080/DB0/dinov2_l14_lc/places365/00_gaussian_noise.npz`.
   CPU tests dulu: `CUDA_VISIBLE_DEVICES= python -B -m research_integration.dual_backbone.dcp_harness_test` dan
   `CUDA_VISIBLE_DEVICES= python -B -m research_integration.dual_backbone.dcp_unit_test` (harus tanpa FAILED).
1. S1 (sekitar 7 menit): `bash research_integration/port_5080/dcp_s1.sh`. Kalau S1 FAILED: berhenti, tempel
   `DCP_S1_REPORT.txt` dan 40 baris terakhir log `port_5080/logs/main_places365_PO_LR_DCPF_s1_00.log`.
2. Hanya kalau S1 PASS: S2 (sekitar 30 menit): `bash research_integration/port_5080/dcp_s2.sh`.
3. Tempel `DCP_S1_REPORT.txt` dan `DCP_S2_REPORT.txt`, plus kolom `dcp_*`/`grad_*` dari 3 baris pertama `batches.csv`
   arm terpilih domain 0. Jangan menafsirkan, jangan mengubah ambang. Commit kedua laporan (tanpa npz/pt) ke `setup-5080`, push.
   Full dev TIDAK dijalankan.

---
