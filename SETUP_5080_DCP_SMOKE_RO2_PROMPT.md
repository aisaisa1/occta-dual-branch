# Prompt for the 5080: DCP S1 -> S2 rerun after the state_dict fix (GPU authorised for S1 and S2 only) (paste between the lines)

---

Otorisasi pengguna: GPU hanya untuk **DCP S1 lalu S2**. BUKAN full dev, closed-set, F1, test stream. **Tidak boleh download apa
pun** (DINOv2 sekarang dimuat hanya dari cache lokal; kalau tidak ada, run menolak, laporkan dan berhenti). SSD /mnt/data_recovery
tetap read-only, jangan remount. Jangan hapus apa pun. Balas singkat, jangan menafsirkan.

0. `cd /home/aisya/work/occta-dual-branch && git pull origin main` (merge). `source research_integration/port_5080/env_5080.sh`
   (env overlay dari langkah sebelumnya, tidak diubah). Cek: `python -c "import torch;print(torch.hub.get_dir())"` dan bahwa di
   dalamnya ada `facebookresearch_dinov2_main/` serta `checkpoints/dinov2_vitl14_pretrain.pth` dan
   `checkpoints/dinov2_vitl14_linear4_head.pth` (yang terunduh kemarin; jangan dihapus). Laporkan path-nya.
1. Tes CPU (tanpa FAILED, harus ada T11 true):
   `CUDA_VISIBLE_DEVICES=-1 python -B -m research_integration.dual_backbone.dcp_harness_test`.
2. Run yang BLOCKED dipindah (bukan dihapus):
   `mkdir -p $VRDD_WORK_ROOT/DOCO_SM/runs/_blocked && mv $VRDD_WORK_ROOT/DOCO_SM/runs/main/places365/PO_LR_DCPF/00_gaussian_noise
   $VRDD_WORK_ROOT/DOCO_SM/runs/_blocked/PO_LR_DCPF_00_no_state_dict_20261122` (hanya kalau folder itu ada dan tanpa COMPLETE.json).
3. Jalankan:
   ```
   nohup bash -c 'bash research_integration/port_5080/dcp_s1.sh && bash research_integration/port_5080/dcp_s2.sh' \
     > research_integration/port_5080/logs/dcp_smoke_chain2.txt 2>&1 &
   ```
4. Setelah selesai, laporkan lengkap: `research_integration/dual_backbone/DCP_S1_REPORT.txt`, `DCP_S2_REPORT.txt`, dan (hanya kalau
   GO) `DCP_S2_FULL_REPORT.txt`, plus `logs/dcp_smoke_chain2.txt`. Kalau ada FAILED: baris error-nya (grep -n "Error\|BLOCKED\|Traceback"
   -A3 di log arm itu), bukan dump config.
5. Commit ke `setup-5080` dan push: laporan, `dcp_smoke_chain2.txt` (git add -f), dan per arm DCP: run_state.json, metrics.json,
   batches.csv, COMPLETE.json (ke research_integration/dual_backbone/dcp_smoke_runs/<arm>/<domain>/). Jangan commit npz/pt.

---
