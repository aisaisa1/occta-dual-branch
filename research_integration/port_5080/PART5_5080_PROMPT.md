# Prompt Bagian 5 (RTX 5080): suite eksperimen final PACE (E0–E12)

Spesifikasi lengkap ada di `research_integration/port_5080/PACE_FINAL_SPEC.md` (salinan verbatim dari peneliti, bagian
A–Q). Prompt ini menambahkan empat hal:
1. fakta yang sudah diaudit dari kode di laptop 3060, yang harus diverifikasi ulang di 5080;
2. konflik antara spec dan implementasi;
3. peta reuse run 5080 yang sudah ada;
4. urutan dan anggaran GPU.

Kalau prompt ini dan spec bertentangan, ikuti prompt ini untuk butir yang disebut eksplisit di sini. Selain itu
ikuti spec.

**Izin GPU:** prompt ini adalah izin GPU eksplisit untuk Bagian 5. Satu job GPU pada satu waktu. Sebelum mulai, cek
`nvidia-smi`. Kalau ada proses lain di GPU, jangan dimatikan: tunggu, lalu laporkan.

## 0. Aturan tetap (sama dengan Bagian 1–4)
- Jangan ubah DOCO upstream (`imagenet/method/doco.py`, `octta_*.py`) atau file frozen/hash-pinned (run_sm8.py,
  FREEZE.json, closed_lists.py, build_p1*.py, tables_part2.py, tables_part3.py). Perilaku baru masuk lewat file baru.
- Label hanya untuk evaluasi offline dan arm ORACLE yang diberi tanda jelas.
- Tidak ada unduhan tanpa izin. Kalau ada yang kurang, catat BLOCKED untuk eksperimen terkait saja.
- SSD /mnt/data_recovery read-only: jangan di-remount, jangan ntfsfix, jangan ditulis.
- Jangan menghapus apa pun. Run yang gagal dipindah ke `runs/_blocked_rw` atau `PACE_FINAL_EXPERIMENTS/failures/`.
- Parameter, grid, dan aturan keputusan dikunci di `00_protocol/frozen_config.yaml` dan di-commit **sebelum** run
  konfirmatori pertama. Amandemen ditulis sebelum run berikutnya.
- Angka 5080 tidak dicampur dengan angka 3060. Uji A1/A3 di 3060 (`strong_method/PILOT_PACE_ABL.md`) adalah studi
  terpisah dan tidak dimasukkan ke tabel 5080.
- Commit ke setup-5080, tanpa npz/pt/checkpoint (taruh di disk lokal, catat hash-nya saja). Semua file teks LF: cek
  `grep -c $'\r'`. Akhiri pesan commit dengan:
  `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`
- Root kerja: `$VRDD_5080_ROOT/PACE_FINAL_EXPERIMENTS/` (disk lokal). Hanya md/csv/json/pdf/png kecil yang masuk ke
  `research_integration/port_5080/PACE_FINAL/` di repo.

## 1. Fakta implementasi dari kode (diaudit di 3060, verifikasi ulang di 5080 dan kutip file:baris di audit)
| # | Pertanyaan | Jawaban dari kode | Lokasi |
|---|---|---|---|
| E0.1 | Di mana K2 bekerja? | Input dan output K2 adalah logit 1000-d, tetapi koreksinya terjadi di ruang fitur CLS 768-d. Fitur direkonstruksi dengan f = (L − b)·W⁺; ini eksak karena W (1000×768) full column rank, kecuali error fp16 pada logit tersimpan (ukur dan laporkan). Lalu z-score per dimensi dengan momen batch EMA, re-colour dengan momen source, dan kembali ke logit lewat f·Wᵀ + b. Istilah yang benar: "kalibrasi fitur CLS penultimate, diimplementasikan post-hoc dari logit". K2 tidak feedback ke routing, loss, atau optimizer. | `strong_method/diag/final_tables_k2.py` class K2; `port_5080/tables_part2.py` (impor) |
| E0.2 | Statistik source dan target | Source = `train_info` DOCO: std/mean CLS ViT tanpa prompt dari 300 citra ImageNet-train. Di 5080 dipakai tensor 3060 (`source_stats_3060.pt`, hash dicek), karena permutasi DataLoader beda antara torch 2.0.1 dan 2.11. Target = mean/std batch dari **semua** 64 sampel (known dan unknown), EMA ρ=0.9, inisialisasi = momen batch pertama, eps 1e-6 pada std. State dibawa lintas domain dalam satu stream. | `port_5080/linux_paths.py:81-115`, `final_tables_k2.py` |
| E0.3 | DINOv2 | Official `dinov2_vitl14_lc` dari torch hub cache lokal: backbone `dinov2_vitl14_pretrain.pth` + head linear-4 1000 kelas buatan Meta (`dinov2_vitl14_linear4_head.pth`). Semua parameter `requires_grad=False`, eval, tanpa adaptasi. Catat sha256 kedua checkpoint dan transform input dari `dino_list_infer.py`. | `shared_trunk/prompt_dino.py:29-46`, `port_5080/dino_list_infer.py` |
| E0.3 | Fusi | kelas = (logsm K2(ViT) + logsm DINO)/2; deteksi = Z(lse K2(ViT)) + Z(lse DINO), Z = RunningZ kausal (EMA 0.99, batch pertama pakai statistiknya sendiri). Bobot 0.5 dan z-sum dipilih di **dev** (Places365, SSB-Hard) pada protokol DB1. | `dual_backbone/final_system.py`, `dual_backbone/PROTOCOL_DB1_DEV.md` |
| E0.4 | DOCO | Prompt 8 token. Routing: cos-sim CLS (pakai saved prompt kalau sudah ada) ke bobot head → skor OOD (1−max cos)·100 → FIFO 512 → KMeans(2, random_state 0, n_init 10). Loss = ‖σ−σ_s‖ + ‖μ−μ_s‖ + β·‖S_prompt − S_raw‖_F, β=0.5. Bootstrap: 50 langkah (warmup_step) pada batch pertama yang punya > 1 sampel ID. Refine: 1 langkah per batch. AdamW dibuat ulang setiap batch, `AdamW([prompts], lr=0.1)` dengan default torch (betas 0.9/0.999, eps 1e-8, wd 0.01). Saved prompt = (1−α)·lama + α·baru dengan α=0.999, jadi praktis = prompt terbaru. | `imagenet/method/doco.py:63-64, 81-140, 160-210, 264-310, 409-433`; `imagenet/cfgs/ood_doco.yaml` |
| E0.5 | Timing prediksi | Sampel routed-ID pada batch refine: logit dari forward **sebelum** optimizer.step pada batch yang sama. Sampel routed-OOD: diinferensi **setelah** update, dengan prompt yang sudah diperbarui oleh batch yang sama. Ini transduktif dalam batch, standar TTA, tanpa label; laporkan apa adanya. K2 dan RunningZ memakai momen batch saat ini (EMA diperbarui sebelum batch dikoreksi). | `doco.py:264-300`, `final_tables_k2.py` |
| E0.1–5 | F | PersistentAdamW: state (step, exp_avg, exp_avg_sq) disalin ke Parameter prompt baru di build dan dibaca kembali setelah step. Bootstrap memakai lr native, refine memakai lr×6.5. | `strong_method/run_sm8.py:65-127` |
| E0.6 | Asal γ=6.5 | Rasio median live step native/PO dari smoke SM-1 di Places365 (dev), diukur sekali. Tidak pernah di-grid. | `strong_method/run_sm8.py:6-7`, `PROTOCOL_SM5.md` |
| E0.6 | Asal ρ=0.9 | Dipilih a priori di diag d30 (satu nilai, tanpa grid). **Tetapi** keluarga K2 sendiri dipilih dari eksplorasi d30/d31 yang melihat angka IN-C pada keenam stream. | `strong_method/diag/d30_calibration.py` |
| E0.8 | Ukuran sampel | Nominal 5000 known + 5000 unknown, tetapi drop_last memberi 156 batch × 64 = 9.984 per domain (4.992 + 4.992). IN-C: 15 domain sev 5 urutan `ood_doco.yaml`. LAION-C: 6 domain intensity 3 (ORDER_1), **bukan 15**. Rasio native: NUM_ID 5000 tetap, NUM_OOD = r·5000/(1−r); skrip upstream hanya memakai r ≤ 0.5. | `imgnetcXratio_octta.sh`, P1 manifest |

## 2. Konflik spec vs implementasi (tulis di implementation_audit.md, jangan diubah diam-diam)
- **C1, istilah K2.** Spec menyebut "embedding calibration". Yang benar: kalibrasi fitur CLS yang direkonstruksi dari
  logit (eksak modulo fp16). E6A memakai ruang fitur 768-d hasil rekonstruksi, dengan nama itu. Bukan hard fail: posisi
  K2 jelas dari kode.
- **C2, pre-registrasi.** K2 (termasuk ρ=0.9) dan bobot fusi dipilih dalam eksplorasi yang melihat IN-C. Karena itu:
  - IN-C dilaporkan sebagai benchmark pengembangan.
  - LAION-C (dijalankan setelah PACE dibekukan) dan closed-set IN-A/R/Sketch/L adalah evaluasi out-of-sample pertama.
  - Tidak ada hasil lama yang diberi label pre-registered.
  - Hipotesis baru E3–E12 menjadi konfirmatori hanya jika aturannya di-commit sebelum run.
- **C3, LAION-C 15 domain.** LAION-C punya 6 domain, jadi E1/E2/E10 di LAION memakai 6 domain.
- **C4, E5 rasio 0.75/0.90.** Ini butuh NUM_OOD 15.000/45.000 per domain di definisi native; sebagian besar sumber
  OOD tidak cukup. Audit dulu jumlah citra unik tiap sumber OOD. Aturan yang dikunci:
  - r ≤ 0.5: native (5000 known, NUM_OOD = r·5000/(1−r)).
  - r > 0.5: unknown = min(5000, tersedia), known = unknown·(1−r)/r, tanpa replacement. Diberi label "non-native",
    dengan N aktual dicatat.
  - r = 0: AUROC/H = N/A. Run closed-set IN-C Bagian 1 boleh dipakai ulang kalau definisinya identik.
- **C5, Bagian 4 vs E3.** E3 menggantikan Bagian 4. Grid E3 = [1, 2, 4, 6.5, 8, 10] untuk reset dan persistent.
  - Kalau Bagian 4 belum dijalankan: jangan jalankan Bagian 4. Tulis amandemen A2-2 di
    `strong_method/PILOT_PACE_ABL.md` (grid diganti sebelum ada run A2).
  - Kalau sebagian Bagian 4 sudah jalan: sel s ∈ {1, 6.5} dipakai ulang, sel 2.5 dan 13 dilaporkan sebagai
    eksploratif, lalu jalankan sel yang kurang.
  - Harness tetap `run_lrf.py` sesuai Bagian 4 Tahap 1, termasuk Gate 1–3 parity. Tambahkan log per batch E3 (norm
    grad, norm Δprompt, norm m/v, cos grad t vs t−1, step index, accepted/rejected, NaN) **hanya** sebagai output
    tambahan yang tidak mengubah trajektori. Gate bitwise RS10 ≡ A0 dan PS65 ≡ PO_LR harus tetap lolos dengan logging
    aktif.
- **C6, DEV.** Dev = Places365 IN-C seed 1 (dipakai sejak SM-1). E3 dan E9 memilih di sini saja. Places365 tetap
  dilaporkan di E1, dengan catatan "dev stream". Uji konfirmatori memakai 5 stream lainnya.
- **C7, statistik.** Unit = benchmark × stream × seed (18 cluster IN-C, 18 LAION). Domain dirata-rata di dalam unit.
  Dipakai CI 95% bootstrap cluster (resample stream, seed di dalamnya) dan Holm untuk H1–H5 utama. Unit 90-domain
  dari laporan lama tidak dipakai untuk inferensi.
- **C8, TRIADE "2 prompt".** TRIADE = dua trajektori terpisah: PO_LR (kelas) dan PO_LR_ALL (skor). Biaya E8 dihitung
  sebagai 2 run ViT.

## 3. Peta reuse (run 5080 yang sudah ada; verifikasi hash/manifest dulu, lalu tandai REUSABLE)
- **IN-C, 6 stream × seed 1–3, rasio 0.5:** A0 (seed 1 = cache P1), PO_LR, PO_LR_ALL, Source (kalau ada), DINOv2-L lc
  logits (Bagian 2).
- **LAION-C, 6 domain × 6 stream × seed 1–3:** yang sama dari Bagian 2.
- **Closed-set:** IN-C (Bagian 1), IN-A/R/Sketch/L (Bagian 3).
- **Akibatnya, tanpa GPU baru (CPU, dari logit tersimpan):**
  - E1 (M0–M7);
  - seluruh E2 (K2 dan DINO post-hoc pada A0 dan PO_LR, termasuk A010 dan A011);
  - E4 (P0–P7, mask `used` ada di outputs.npz);
  - E6, E7, E11, E12;
  - E9 untuk ρ, α, dan eps;
  - E8 B0 (timing Bagian 2).
  Ini sah karena K2 dan fusi tidak feedback ke trajektori. Sebelum dipakai, gate parity CPU: E1/E2 harus mereproduksi
  TABLES_PART2_5080 (max |selisih| = 0.0000).

## 4. GPU baru yang dibutuhkan (estimasi ~30 menit per arm per stream IN-C; LAION ~12 menit)
| Tier | Eksperimen | Run baru | Estimasi |
|---|---|---|---|
| 1 | E3 dev: 2 mode × 6 lr, Places365 s1, dikurangi 2 sel yang sudah ada | 10 | ~5 jam |
| 1 | E3 test O4/O5 (5 stream × 3 seed), kalau s* bukan sel yang sudah ada | ≤ 30 | ≤ 15 jam |
| 1 | E8 B1/B2: TRIADE dengan budget backward atau wall-clock disamakan dengan PACE (varian berlabel budget-limited), IN-C seed 1, 6 stream | ~12 | ~6 jam |
| 2 | E5A: r ∈ {0.10, 0.25, 0.75, 0.90} × {A0, PO_LR} × 6 stream × seed 1 | 48 | ~24 jam (bervariasi menurut N) |
| 2 | E10: S1 dan S2 × {A0, PO_LR, PO_LR_ALL} × 6 stream × seed 1, IN-C | 36 | ~18 jam |
| 3 | E5A seed 2–3; E5B (2 urutan blok); E10 seed 2–3 dan LAION; E9 γ×ρ di luar dev | sisanya | ~100+ jam |

Eksekusi tier demi tier. Setelah tier 1 dan setelah tier 2, tulis laporan stage dan commit. Tier 3 hanya dijalankan
kalau disk cukup.

Disk: outputs.npz ≈ 20 MB per domain IN-C, jadi sekitar 300 MB per run. Hitung kebutuhan sebelum tier 2. Kalau sisa
disk < 1,5× kebutuhan, berhenti di tier itu dan laporkan.

## 5. Urutan kerja
1. **E0** (CPU, plus satu smoke GPU 1 batch/1 domain/1 stream untuk VRAM dan parity).
   - Tulis seluruh file `00_protocol/` dari spec bagian B, dengan bagian 1–2 di atas sebagai titik awal (verifikasi,
     kutip baris).
   - Uji metrik sintetis E0.7.
   - Commit, lalu laporkan ringkas: temuan, parameter final, jumlah run setelah dedup, disk, PASS/BLOCKED.
   - Lanjut otomatis kecuali ada HARD FAIL.
2. **E1, E2, E4, E6, E7, E11, E12, E9 (ρ/α/eps), E8 B0** dari logit tersimpan (CPU), dengan gate parity bagian 3.
3. **GPU tier 1:** E3, E8 B1/B2. Lalu E9 γ×ρ di dev dari trajektori E3 persistent ditambah K2 post-hoc.
4. **GPU tier 2:** E5A seed 1, E10 seed 1.
5. **Tabel dan figur paper** (spec bagian P), `paired_statistical_tests.csv` dengan Holm, dan laporan akhir.
6. **Tier 3** kalau disk dan waktu cukup.

## 6. Hipotesis dan aturan keputusan (kunci di frozen_config.yaml sebelum run; ambang ini berlaku kecuali E0 menemukan alasan tertulis untuk mengubahnya sebelum ada angka)
- **H1** (M5 − M4, M2 − M1): ΔH > 0 dengan CI 95% cluster di atas 0, setelah Holm.
- **H2** (E4): P2 − P1 dan P5 − P1. Pemisahan populasi "perlu" jika P2 − P1 ≥ +0.50 H dengan CI > 0 **dan**
  P2 − P5 ≥ +0.50 dengan CI > 0. "Tidak perlu" jika CI P2 − P1 ≤ 0. Selain itu inkonklusif.
- **H3** (E3): persistent@s*_p − reset@s*_r ≥ +0.50 H dengan CI > 0 di 5 stream test.
- **H4** (E6C): proporsi pasangan known-unknown wrong→correct > correct→wrong akibat K2 (hitung exact dengan ranking,
  O(N log N)).
- **H5** (E8): margin non-inferioritas PACE vs TRIADE+K2+DINO = −0.50 H, ditetapkan sekarang. Non-inferior jika batas
  bawah CI ΔH > −0.50.
- **H6** (E7): deskriptif. Aturan pemilihan failure case: 3 sel (korupsi × OOD) dengan ΔH(M5 − M4) terbesar dan 3
  terkecil, rata-rata 3 seed.

## 7. Laporan akhir
- Folder `PACE_FINAL_EXPERIMENTS/` lengkap sesuai spec bagian P dan Q.
- Ringkasan per stage: completed/failed/pending, hasil utama dan negatif, status H1–H6, lokasi file.
- Push ke setup-5080, lalu berhenti. GPU dibiarkan kosong.
