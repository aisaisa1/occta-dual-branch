# G0 inventaris PART 27

Ditulis 19 Des 2026, CPU, baca saja. Belum ada metrik ACC/AUROC/H atau metrik token yang dihitung untuk berkas ini.
R = `~/DOCO_5080_rw`. Seed = inisialisasi prompt; urutan sampel sama untuk semua seed.

| Item | IN-C (s1, s2, s3) | LAION-C int 3 (s1, s2, s3) | LAION-C int 1 (s1, s2, s3) |
|---|---|---|---|
| 1. Logit prompt beku di P_0 | **tidak ada** | **tidak ada** | **tidak ada** |
| 1b. ViT murni tanpa prompt | ada, 90 domain | ada, 36 domain | tidak ada |
| 2. Logit adaptif V dan A, DINOv2 | ada | ada | ada |
| 3. Snapshot prompt | akhir tiap domain (15 per stream) | akhir tiap domain (6) | akhir tiap domain (6) |
| 4. Urutan sampel ViT murni = run adaptif | identik 90/90 | identik 36/36 | tidak berlaku |
| **D1 primer (B0, B1, B4, B5)** | **BLOCKED** | **BLOCKED** | **BLOCKED** |
| **D2** | bisa | bisa | bisa |

## 1. Prompt beku
- Semua arm di `R/{work,work_laion,work_laion1}/DOCO_SM/runs` meng-update prompt. Tidak ada arm dengan prompt tetap di P_0.
- ViT murni (tanpa token prompt): `R/PACE_FINAL_EXPERIMENTS/01_main/source/{imagenet_c,laion_c}/<stream>/<NN_domain>.npz`, logit float16, transform dan daftar sampel P1 (`pace_final/source_open.py`). Deterministik, jadi sama untuk semua seed. Ini **bukan** pengganti prompt beku: token acak P_0 sendiri bisa mengubah logit.

## 2. Logit adaptif dan statistik
- V = `PO_LR_MLL2`, A = `PO_LR_ALL`, `outputs.npz` float16. Teks PART 27 menulis V = PO_LR, tetapi cabang V TRIADE-FCS yang dilaporkan (T-M1-FCS, A0 PART 25) adalah `PO_LR_MLL2`. Dipakai MLL2, karena R0 mensyaratkannya.
- Tag: main/seed2/seed3, L_main/seed2_laion/seed3_laion, L1_main/seed2_laion1/seed3_laion1.
- K2: `source_stats_3060.pt` (300 gambar sumber). FCS: `strong_method/diag/fcs_source_stats_30k.npz`.
- Fitur tidak tersimpan. Fitur direkonstruksi dari logit fp16, sama untuk semua arm.

## 3. Snapshot prompt
- `boundary_state.pt` tiap domain: `adapted_prompt_stats[2]` (saved) dan `mutable_model["model.prompts"]` (live), float32, (1, 8, 768). Hanya satu lapisan yang di-prompt, yaitu input (`imagenet/method/vpt.py`).
- Dicek: 540 snapshot IN-C dan 432 snapshot LAION-C, semuanya lengkap. Tidak ada snapshot per batch. `batches.csv` hanya menyimpan norma Frobenius prompt per batch.
- P_0 tidak tersimpan, tetapi bisa dibangun ulang di CPU:
  - seed 1: build native dengan RNG_SEED 1; SHA-256 **sama persis** dengan `initial_prompt_hash` di log (`f2742cce…`);
  - seed 2 dan 3: generator `run_sm8.py:269-281`; norma 2,829700 dan 2,833814, sama dengan `init_prompt_norm` di log (selisih < 1e-6).
- Inisialisasi = acak uniform (xavier). V dan A memakai P_0 yang sama untuk seed yang sama.

## 4. Urutan
- `sample_id_sha256` per domain di `SOURCE_MANIFEST.json` = `metrics.json` P1 untuk 126/126 domain, dan vektor label sama dengan semua run adaptif (2 arm × 3 seed). ID per domain terurut dan batch = 64 berurutan, jadi batch juga identik.

## Biaya GPU untuk membuka D1 (TIDAK dijalankan, menunggu persetujuan)
- Yang hilang: logit dengan prompt = P_0(seed), tanpa update. Satu pass inferensi melayani V dan A, karena P_0 keduanya sama.
- Waktu acuan: ViT murni 17,3 s/domain, VRAM puncak 1,0 GiB (`SOURCE_MANIFEST.json`). Delapan token tambahan pada 197 token menambah sedikit.

| Benchmark | run (stream × seed) | domain | perkiraan |
|---|---|---|---|
| IN-C | 18 | 270 | 1,3 jam |
| LAION-C int 3 | 18 | 108 | 0,5 jam |
| LAION-C int 1 (opsional) | 18 | 108 | 0,5 jam |
