# Prompt 5080 (bagian 1 dari 2): F + K2 + DINOv2 — Tabel 1 (ImageNet-C) penuh di GPU, kolom IN-C Tabel 3, Tabel 4 ablation;
# inventaris untuk Tabel 2 (LAION-C) dan kolom IN-A / IN-R / IN-Sketch / IN-L Tabel 3 (bagian 2 menyusul)

Hanya sesi ini yang boleh commit dan menjalankan GPU di 5080. Balas singkat dalam Bahasa Indonesia.
Pengguna menempelkan prompt ini = izin GPU untuk tahap 2 di bawah (Tabel 1 + logit DINO closed-set). Tidak ada download.
SSD /mnt/data_recovery read-only: jangan remount, jangan ntfsfix, jangan menulis ke sana. Jangan menghentikan proses lain.

## Yang dipakai (jangan diubah)
- ViT-B/16 augreg2, **preprocessing P1** (CenterCrop 224 + Normalize 0,5) lewat harness 5080 (`run_stream_linux.sh` → `run_sm_linux`
  → `run_sm8`), statistik source DOCO yang ditransport (amandemen A1), urutan sampel = daftar P1 di `port_5080/p1_samples`.
- **F** = arm `PO_LR` (AdamW persisten, lr × 6,5). **DOCO+P1** = cache P1 (seed 1) dan arm `A0` (seed 2–3).
- **K2** = kalibrasi momen EMA kausal (0,9) pada logit ViT, CPU, identik dengan versi 3060 (`strong_method/diag/final_tables_k2.py`).
- **DINOv2** = `dinov2_vitl14_lc` resmi, beku, transform evaluasinya sendiri, dari cache hub lokal (`dino_list_infer.py`).
- **Fusi** = LOGP (rata-rata log-softmax) untuk kelas, ZRUN (RunningZ energi ViT + RunningZ energi DINO) untuk skor, identik
  dengan `dual_backbone/final_system.py`.

## 1. Persiapan dan inventaris (CPU)
1. `git pull origin main` (merge ke setup-5080). `source research_integration/port_5080/env_5080.sh` (termasuk `VRDD_5080_ROOT`
   seperti saat closed-set dijalankan; `DB0_OUT` = folder DB0 tempat logit DINO stage0 places365/ssb_hard sudah ada).
2. `bash research_integration/port_5080/fk2d_chain.sh inventory`
3. Tempel isi `research_integration/port_5080/FK2D_INVENTORY.json`. **BERHENTI** jika: ada `images_missing_domains` yang tidak
   kosong, `dino_hub_cache` false, atau run closed-set (`A0_s2/3`, `PO_LR_s1..3`) < 15. Jangan download apa pun.

## 2. GPU: Tabel 1 + logit DINO closed-set (background, perkiraan lihat `gpu_hours_estimate`, kira-kira 15–20 jam)
Pastikan GPU kosong (`nvidia-smi`), lalu:
```
nohup bash research_integration/port_5080/fk2d_chain.sh gpu > research_integration/port_5080/logs/fk2d_gpu.out 2>&1 &
```
Urutan per stream (Places365, Textures, iNaturalist, SUN, SSB-Hard, NINCO): build_p1 bila manifest belum COMPLETE → PO_LR seed 1–3
→ A0 seed 2–3 → logit DINO. Lalu logit DINO closed-set. Resume-safe; run yang sudah COMPLETE dilewati. Progres:
`research_integration/port_5080/logs/fk2d_chain.txt` dan `logs/pipeline.txt`.
Jika FAILED/BLOCKED: berhenti, tempel ekor log, jangan perbaiki kode sendiri; pindahkan direktori gagal ke
`$VRDD_WORK_ROOT/_blocked_rw/`. Jangan menghapus apa pun.

## 3. Tabel (CPU) setelah `GPU COMPLETE`
```
bash research_integration/port_5080/fk2d_chain.sh tables
```
Tempel isi `research_integration/port_5080/TABLES_FK2D_5080.md` (Tabel 1, uji berpasangan, Tabel 3, ablation).
Commit `TABLES_FK2D_5080.md`, `TABLES_FK2D_5080.json`, `FK2D_INVENTORY.json`, `logs/fk2d_chain.txt`, dan metrics.json/COMPLETE.json
run baru (jangan npz/pt) ke `setup-5080`, push, berhenti.

## Tabel 2 (LAION-C) dan kolom IN-A / IN-R / IN-Sketch / IN-L Tabel 3: JANGAN dijalankan dari prompt ini
Harness LAION-C belum diport ke Linux (path sampel `E:\DOCO\...`, cache P1 LAION khusus Windows). Loader closed-set IN-A/R/Sketch/L ada di kode DOCO tetapi belum diport ke harness 5080. Cukup laporkan `laion_candidates`,
`table2_laion_ood_dirs`, dan `table3_datasets` dari inventaris. Port dan prompt bagian 2 menyusul berdasarkan laporan ini.

Format tabel mengikuti paper DOCO: Tabel 1/2 per dataset OOD ACC dan AUC, kolom Avg. ACC / AUC / H-score; Tabel 3 kolom
IN-C, IN-A, IN-R, IN-Sketch, IN-L, Avg.; Tabel 4 ablation.
