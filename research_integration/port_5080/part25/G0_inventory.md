# G0 inventaris artefak cabang A (PART 25)

Dibuat 2026-12-18 19:34:38, CPU, baca saja.

## imagenet_c
- runs root `/home/aisya/DOCO_5080_rw/work/DOCO_SM/runs`, tags {1: 'main', 2: 'seed2', 3: 'seed3'}, DINOv2 `/home/aisya/DOCO_5080_rw/DB0/dinov2_l14_lc`
- stream×seed×domain dengan PO_LR_MLL2 + PO_LR_ALL + DINOv2 lengkap: **270/270**
- `outputs.npz` PO_LR_ALL berisi: pred (9984,) int16, negent (9984,) float32, used (9984,) bool, logits (9984, 1000) float16, labels (9984,) int64

## laion_c
- runs root `/home/aisya/DOCO_5080_rw/work_laion/DOCO_SM/runs`, tags {1: 'L_main', 2: 'seed2_laion', 3: 'seed3_laion'}, DINOv2 `/home/aisya/DOCO_5080_rw/DB0/dinov2_l14_lc/laion_c`
- stream×seed×domain dengan PO_LR_MLL2 + PO_LR_ALL + DINOv2 lengkap: **108/108**
- `outputs.npz` PO_LR_ALL berisi: pred (9984,) int16, negent (9984,) float32, used (9984,) bool, logits (9984, 1000) float16, labels (9984,) int64

## laion_c_i1
- runs root `/home/aisya/DOCO_5080_rw/work_laion1/DOCO_SM/runs`, tags {1: 'L1_main', 2: 'seed2_laion1', 3: 'seed3_laion1'}, DINOv2 `/home/aisya/DOCO_5080_rw/DB0/dinov2_l14_lc/laion_c_i1`
- stream×seed×domain dengan PO_LR_MLL2 + PO_LR_ALL + DINOv2 lengkap: **108/108**
- `outputs.npz` PO_LR_ALL berisi: pred (9984,) int16, negent (9984,) float32, used (9984,) bool, logits (9984, 1000) float16, labels (9984,) int64

## Statistik sumber
- μ_S, σ_S (K2): `port_5080/source_stats_3060.pt` sha256 1646764d75ebaf1198311ff7ed0c128cfdc0d3bd3f07a8d1fd0f2b3addaaf6ed, 768-d, 300 gambar ImageNet-train, raw CLS post-norm (doco.py:311-349, linux_paths.py:86-115)
- FCS: `strong_method/diag/fcs_source_stats_30k.npz` sha256 9dd99626469ece89085efcd4842833690ff82d6be54687063f38ffafc7c9983e (== 9dd99626469ece89085efcd4842833690ff82d6be54687063f38ffafc7c9983e: True); mu (768,), Ct_half (768, 768), sd (768,)
- head W (1000, 768), b (1000,) (`strong_method/diag/head_vitb_augreg2_wb.npz`)

## Temuan
- **Fitur cabang A (768-d) TIDAK tersimpan.** Yang tersimpan hanya logit **float16** (9 984 × 1000 per domain), mask routing `used` (bool; untuk PO_LR_ALL selalu True, karena admit-all), pred, negent, label.
- Fitur direkonstruksi `f = (L − b)·W⁺ᵀ` dari logit fp16. Ini **persis definisi TRIADE-FCS yang dilaporkan** (sm15_fcs_analyze.py:38,121-124), jadi R0 dan semua arm memakai jalur yang sama. Lantai fp16: residual relatif ≈ 1e-4 (PART 21 G-lin; cek sintetis PART 24: 3,8e-4). Dicatat sebagai keterbatasan (Q6).
- Mask routing: tidak dihitung ulang. Cabang A memang tidak memakai routing untuk update (mask all-ones); arm PART 25 memilih populasi dari energi, bukan dari router.
- Urutan stream dan seed: urutan sampel = cache P1 (identik antar seed); seed = init prompt (run_sm8.py:269-281).
- Label: kolom `labels` (−1 = unknown), hanya untuk metrik, arm oracle A5/A6, dan subsampel replay-ratio.

## Ekstraksi fitur fp32 (TIDAK dijalankan; Q1)
Butuh run ulang PO_LR_ALL (dan PO_LR_MLL2 kalau cabang V juga ingin fp32) di GPU dengan hook `vit.head` seperti `online/pace_online.py:105-121`. Perkiraan dari waktu terukur PO_LR_ALL 136,7 s/domain (`08_efficiency/branch_efficiency.csv`): IN-C 6 stream × 3 seed × 15 domain = 270 domain ≈ 10,3 jam; LAION-C int 3 dan int 1 masing-masing 108 domain ≈ 4,1 jam; total ≈ 18,5 jam GPU untuk cabang A saja (≈ 34 jam bila MLL2 ikut). Catatan: PART 11 menunjukkan trajektori tidak reproducible bitwise (near-tie K-Means), sehingga run ulang akan menghasilkan logit yang berbeda dari angka TRIADE-FCS yang dilaporkan. Menunggu persetujuan Aisya; tidak ada GPU yang dipakai di PART 25.

## Kausalitas fusi (G0.3)
- RunningZ `dual_backbone/final_system.py:49-55`: batch t dinormalisasi dengan (m, v) yang hanya berisi batch < t (baris 53 sebelum update baris 54-55); batch pertama memakai momennya sendiri (baris 51-52) = batch ≤ t.
- K2 `strong_method/diag/final_tables_k2.py:53-57` dan EMAFC `strong_method/sm15_fcs_analyze.py:59-61`: update dengan batch t, lalu memetakan batch t → hanya batch ≤ t.
- Loop domain/batch berurutan `sm15_fcs_analyze.py:113-131`; tidak ada pass kedua, tidak ada statistik dari domain berikutnya. Dua run (V, A) dan DINOv2 hanya digabung per sampel; tidak ada informasi masa depan.
- Engine PART 25 memakai urutan yang sama (`RZ`, `Ref.upd` lalu map).
