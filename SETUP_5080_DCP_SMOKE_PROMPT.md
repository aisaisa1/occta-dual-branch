# Prompt for the 5080: DCP smoke S1 -> S2 (GPU AUTHORISED by the user for S1 and S2 only) (paste everything between the lines)

---

Otorisasi pengguna: GPU untuk **DCP S1 lalu S2 otomatis** (tanpa minta izin lagi di antaranya). TIDAK termasuk full dev, test
streams, download baru, atau eksperimen lain. Hanya satu sesi yang boleh commit dan menjalankan GPU di 5080. Balas singkat
dalam Bahasa Indonesia. Jangan mengubah upstream, protokol frozen, ambang, atau konfigurasi.

0. `git pull origin main` (merge). Baca `research_integration/dual_backbone/AUDIT_DCP.md` (bagian 7 dan Implementation I1).
   `source research_integration/port_5080/env_5080.sh` (work root OCTTA default, BUKAN work_closed).
   Pastikan ada (COMPLETE): `$VRDD_WORK_ROOT/DOCO_SM/runs/main/places365/PO_LR/00_gaussian_noise`, `01_shot_noise`, dan
   `PO_LR_ALL/00_gaussian_noise`, `01_shot_noise`; serta `/media/aisya/Data/DOCO_5080/DB0/dinov2_l14_lc/places365/00_gaussian_noise.npz`
   dan `01_shot_noise.npz`. Kalau ada yang tidak ada: laporkan dan berhenti.
   Tes CPU dulu (harus tanpa FAILED):
   `CUDA_VISIBLE_DEVICES= python -B -m research_integration.dual_backbone.dcp_harness_test` dan
   `CUDA_VISIBLE_DEVICES= python -B -m research_integration.dual_backbone.dcp_unit_test`.
1. Satu job GPU saja. Kalau F1, closed-set, atau job GPU lain masih jalan, biarkan selesai (jangan dihentikan). Jalankan:
   ```
   nohup bash -c 'while pgrep -f "f1_extract|run_sm_closed|closed_source|build_p1|run_sm_linux|db1_e4_knn|stage0_infer" >/dev/null \
       || [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; do sleep 60; done
     bash research_integration/port_5080/dcp_s1.sh && bash research_integration/port_5080/dcp_s2.sh' \
     > research_integration/port_5080/logs/dcp_smoke_chain.txt 2>&1 &
   ```
   (`dcp_s1.sh` berhenti sendiri kalau parity gagal; `dcp_s2.sh` menolak jalan tanpa S1 PASS dan berhenti setelah gerbang S2.)
   S2 = PO_LR_DCP4 dan PO_LR_DCP3 (paired, lr_U 1e-4 / 1e-3) domain 0-1, lalu PO_LR_DCPS<lr terpilih> (shuffled). CLS-only
   dan DOCO_DCP BUKAN bagian S2 (keduanya untuk full dev nanti).
2. Laporkan setelah rantai selesai:
   - `research_integration/dual_backbone/DCP_S1_REPORT.txt` (lengkap). Kalau S1 FAILED: berhenti, tempel juga 60 baris
     terakhir `research_integration/port_5080/logs/main_places365_PO_LR_DCPF_s1_00.log` dan `run_state.json` arm itu.
   - `DCP_S2_REPORT.txt` (lengkap) dan, hanya kalau GO, `DCP_S2_FULL_REPORT.txt` (lengkap).
   - Kolom `dcp_*` dan `grad_*` dari 3 baris pertama dan 3 baris terakhir `batches.csv` arm terpilih domain 0.
   - Isi `logs/dcp_smoke_chain.txt`.
   Jangan menafsirkan.
3. Simpan semua run (jangan hapus apa pun). Commit ke `setup-5080` dan push: ketiga laporan, `dcp_smoke_chain.txt`, dan untuk
   setiap arm DCP: `run_state.json`, `metrics.json`, `batches.csv`, `COMPLETE.json` (salin ke
   `research_integration/dual_backbone/dcp_smoke_runs/<arm>/<domain>/`). Jangan commit npz/pt.

---
