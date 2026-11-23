# Prompt 5080: PROTOCOL_ST1 Stage 0 (shared-trunk decoupled OCTTA on DINOv2-L). GPU: Stage 0 only (~1-1.5 h).

Hanya sesi ini yang boleh commit dan menjalankan GPU di 5080. Balas singkat dalam Bahasa Indonesia.
Pengguna menempelkan prompt ini = izin GPU untuk **Stage 0 saja**. Tuning dan screen TIDAK boleh dijalankan dari prompt ini.

## 0. Persiapan (CPU)
1. `git pull origin main` (merge ke setup-5080). Baca `research_integration/shared_trunk/PROTOCOL_ST1.md` dan `DESIGN_SHARED_TRUNK.md`.
2. `source research_integration/port_5080/env_5080.sh`. `ST_ROOT` default `$VRDD_WORK_ROOT/DOCO_ST` (di disk data yang
   writable, bukan /mnt/data_recovery).
3. Cek cache DINOv2 lokal (TANPA download): `python -c "import torch,os;h=torch.hub.get_dir();print(h, os.listdir(h), os.listdir(h+'/checkpoints'))"`
   harus memuat `facebookresearch_dinov2_main`, `dinov2_vitl14_pretrain.pth`, `dinov2_vitl14_linear4_head.pth`.
   Jika tidak ada: BERHENTI dan laporkan (jangan download). Jika cache ada di tempat lain: `export ST_TORCH_HOME=<dir yang berisi hub/>`.
4. Cek `$VRDD_DATA_ROOT/ImageNet/train` ada dan berisi 1000 folder kelas. Jika tidak: BERHENTI dan laporkan.
5. Test CPU (wajib, ~5-10 menit):
   `CUDA_VISIBLE_DEVICES=-1 python -B -m research_integration.shared_trunk.unit_test` -> `ALL PASS`
   `CUDA_VISIBLE_DEVICES=-1 python -B -m research_integration.shared_trunk.harness_test` -> `ALL PASS`
   Jika FAIL: BERHENTI, tempel output.
6. Pastikan GPU kosong (`nvidia-smi`). Jangan menghentikan proses lain.

## 1. Jalankan Stage 0 (background)
```
mkdir -p research_integration/shared_trunk/logs
nohup bash research_integration/shared_trunk/st_chain.sh stage0 > research_integration/shared_trunk/logs/stage0.out 2>&1 &
```
Progres: `research_integration/shared_trunk/logs/st_chain.txt`.

## 2. Setelah `STAGE0 COMPLETE`
Laporkan dari `$ST_ROOT/STAGE0_CHECKS.json`, `$ST_ROOT/src_stats_dino_l14.json`, `$ST_ROOT/STAGE0_TIMING.json`:
- G0a max_err dan argmax_equal per k, pass; G0b_mem_gib per k (12/18/21); k12_admitted; G0c pass;
- source stats: seen, sha256;
- B1 domain 0 k=18 dan k=21: runtime_s, peak_gib, acc, auc_energy; tuning_projection_gpu_h.
Salin ketiga JSON itu ke `research_integration/shared_trunk/stage0_5080/`, plus `logs/st_chain.txt` dan
`runs/stage0/places365/*/00_*/metrics.json` (jangan npz/pt), commit ke `setup-5080`, push, BERHENTI.

Jika ada FAILED/BLOCKED atau OOM: berhenti, tempel ekor log, jangan perbaiki kode sendiri. Jangan menghapus apa pun;
direktori gagal dipindah ke `$VRDD_WORK_ROOT/_blocked_rw/`.
