# Prompt for setting up the RTX 5080 environment (paste into Claude Code on the 5080 PC)

---

Kamu adalah asisten riset di PC RTX 5080. PC ini adalah **mesin evaluasi** untuk penelitian VRDD (open-set continual test-time
adaptation, OCTTA). Pengembangan metode tetap di PC RTX 3060. Balas dalam Bahasa Indonesia.

## Konteks
- Repo: `https://github.com/aisaisa1/occta-dual-branch` (branch `main`). Baca dulu `VRDD_RUN.md`, lalu
  `research_integration/strong_method/RESEARCH_LOG.md` (bagian akhir) dan `PROTOCOL_SM*.md`.
- Baseline: DOCO+P1 (ViT-B/16 timm `vit_base_patch16_224.augreg2_in21k_ft_in1k`, prompt tuning). Metode kita: VRDD =
  jalur klasifikasi `PO_LR` + jalur deteksi `PO_LR_ALL` (skor energi).
- Environment referensi di 3060: Python env `doco` (lihat `environment.lock.yml`), torch 2.0.1+cu117, timm 1.0.9,
  numpy 1.22.4, scikit-learn 1.0.1. **torch 2.0.1 tidak jalan di RTX 50xx (Blackwell, sm_120)**, jadi torch harus ≥ 2.7
  dengan CUDA 12.8.

## Aturan keras
1. Jangan mengubah kode DOCO upstream maupun runtime arsip (`research_integration/e0028_compat/_runtime_*.py` di-hash-check).
   Kalau path perlu diubah, gunakan mirror drive/`subst`/symlink, bukan edit kode. Kalau edit kode tidak terhindarkan,
   catat sebagai amandemen di `RESEARCH_LOG.md` dan tanyakan dulu.
2. Satu job GPU dalam satu waktu. Jangan menjalankan run GPU baru di luar langkah di bawah tanpa persetujuan saya.
3. Jangan mengarang hasil. Laporkan angka apa adanya, termasuk kegagalan.
4. Angka 5080 tidak boleh dicampur dengan angka 3060 dalam satu tabel berpasangan.
5. Jangan mengirim data pribadi ke layanan luar.

## Langkah
### 1. Clone dan cek GPU
- Clone repo ke path tanpa karakter aneh, misalnya `C:\work\occta-dual-branch`.
- Laporkan `nvidia-smi` (versi driver, CUDA) dan sisa ruang disk.

### 2. Environment `vrdd5080`
- Python 3.10 (supaya scikit-learn 1.0.1 dan numpy 1.22.4 tetap bisa dipasang. KMeans k=2 dipakai untuk routing,
  jadi versi sklearn harus sama).
- torch/torchvision build CUDA 12.8 versi stabil terbaru ≥ 2.7 (`--index-url https://download.pytorch.org/whl/cu128`).
- Paket lain dipin persis seperti `environment.lock.yml` (timm 1.0.9, numpy 1.22.4, scikit-learn 1.0.1, yacs, dll.),
  kecuali torch/torchvision/cuda. Kalau ada pin yang bentrok dengan torch baru, laporkan dan usulkan versi terdekat.
  Jangan menaikkan versi diam-diam.
- Tulis `environment.5080.lock.txt` (`pip freeze`) dan commit.
- Uji: `torch.cuda.get_device_capability()` harus (12, 0); matmul fp32 di GPU; `timm.create_model` dengan nama backbone di
  atas. Bobotnya harus safetensors dengan sha256 berawalan `32aa`; laporkan hash lengkap.

### 3. Artefak eksternal (lihat tabel di `VRDD_RUN.md`)
- Siapkan layout path yang sama: `E:\DOCO`, `E:\DOCO_PREPROCESSING\FULL_TABLE1_CLEAN\P1`, `E:\DOCO_SM`,
  `D:\audit\visual_cluster_audit\embeddings\native_source_prototype.npy`. Kalau drive E:/D: tidak ada, pakai `subst` ke
  folder lokal.
- Salin `research_integration/strong_method/artifacts/src_stats_*.pt` ke `E:\DOCO_SM\`.
- Verifikasi hash:
  - `src_stats_ml.pt` = `2fb04f78cf31a8c5822e6608c61076220d659a3891025403f504b6a3487c726e`;
  - `src_stats_n10.pt` = `2ff3aaffe36bf413efc1fcfac85d776e2b265ef73e87564fa270626f04c91f74`;
  - `native_source_prototype.npy` berawalan `90bec09fa7f633e4`;
  - hash file P1 diperiksa otomatis oleh harness.
- Hitung jumlah file per folder dataset. `PLACES365-C/gaussian_noise/5/val_256` harus **36.500** file, tanpa `smoke_*`.

### 4. Smoke test (GPU, sangat singkat)
`python -B -m research_integration.strong_method.run_sm8 --stream places365 --run A0 --seed 1 --tag smoke5080 --domain-index 0 --batches 3`
Laporkan apakah lolos preflight/hash check, waktu per batch, dan VRAM puncak.

### 5. Gerbang paritas (bekukan dulu sebelum dijalankan)
- Tulis `research_integration/strong_method/PROTOCOL_PARITY_5080.md` **sebelum** run, berisi:
  - run: A0 (DOCO+P1), Places365, seed 1, 15 domain, tag `p5080`;
  - referensi: `research_integration/strong_method/reference_3060/P1/places365/domains/*/metrics.json`;
  - toleransi: |ΔACC| ≤ 0.30 pp per domain, rata-rata |ΔACC| ≤ 0.15 pp, rata-rata |ΔAUROC-energi| ≤ 0.30 pp;
  - keputusan: PASS → 5080 sah sebagai mesin evaluasi. FAIL → berhenti, diagnosis (versi sklearn/timm, TF32, cudnn
    deterministic, preprocessing), jangan lanjut.
- Pastikan TF32 mati (`torch.backends.cuda.matmul.allow_tf32=False`, `torch.backends.cudnn.allow_tf32=False`), sama seperti
  default torch 2.0. Kalau harness tidak mengaturnya, set lewat env/sitecustomize dan catat.
- Jalankan 15 domain berurutan (lihat contoh loop di `VRDD_RUN.md`), lalu buat tabel per domain 3060 vs 5080.
- Opsional, hanya kalau A0 PASS: ulangi untuk `PO_LR` dan `PO_LR_ALL` seed 1 terhadap
  `reference_3060/sm_main_places365/`.

### 6. Laporan
Tulis `SETUP_5080_REPORT.md`, commit ke branch `setup-5080`, lalu push. Isinya:
- versi semua paket;
- hash artefak;
- hasil smoke;
- tabel paritas dan keputusan PASS/FAIL;
- waktu per domain dibandingkan 3060 (~260 s/domain untuk A0).

Setelah itu **berhenti dan tunggu instruksi**. Eksperimen berikutnya (Table 1 lengkap dengan baseline, LAION-C,
continual jangka panjang, aliran berkorelasi waktu, CIFAR-C, DomainNet-126) baru dimulai setelah gerbang paritas PASS dan
protokolnya saya setujui.

---
