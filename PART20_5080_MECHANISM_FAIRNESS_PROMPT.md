# PART 20 (RTX 5080): mekanisme K2, keadilan baseline, dan penguatan statistik untuk naskah ICORE

Branch kerja: `setup-5080`. Semua path relatif terhadap `research_integration/port_5080/` kecuali disebut lain.
Bahasa laporan: Indonesia. Kerjakan langsung, jangan berhenti setelah membuat rencana.

## 0. Tujuan

Menutup lubang naskah PACE yang tersisa, bukan membuat metode baru:

1. Membuktikan secara kausal mekanisme deteksi K2: pusat (orde pertama) untuk far-OOD, skala (orde kedua) untuk near-OOD.
2. Menghubungkan klaim novelty (P1 all-target vs P2 routed-known) dengan mekanisme itu.
3. Membuat perbandingan baseline adil terhadap preprocessing P1.
4. Menambah seed pada hasil yang masih seed 1, dan satu set uji held-out.
5. Membersihkan tabel efisiensi.

PACE, TRIADE, DOCO, dan semua baseline **tidak diubah**. Semua angka lama tetap berlaku.

## 1. Aturan

1. **Pre-registration dulu.** Sebelum angka X1–X8 pertama dihitung, tulis `PACE_FINAL/20_part20/PREREG_PART20.md` (isi
   §4 prompt ini, disalin verbatim beserta interpretasi yang perlu) dan amandemen `amendment_A20` di
   `PACE_FINAL/experiment_config.yaml`. Commit dan push. Catat hash commit di setiap laporan stage.
2. **Tanpa tuning.** Ambang, grid λ, ukuran populasi, kelompok near/far, metrik, dan cara CI di §3–§4 dibekukan. Kalau ada
   yang harus berubah, tulis amandemen `A20-x` sebelum angka yang terdampak ada, dan sebutkan angka apa yang sudah terlihat.
3. **Label** hanya untuk evaluasi dan populasi ORACLE diagnostik (ditandai jelas). Label tidak boleh masuk routing,
   prompt update, EMA yang diklaim unlabeled, atau pemilihan parameter.
4. **Jangan edit** file yang di-hash-pin atau modul harness beku (`posthoc.py`, `tables_part2.py`, `final_tables_k2.py`,
   `run_sm*.py`, `build_p1*.py`, `laion_c/patch*.py`, runtime arsip). Fungsi baru ditulis di file baru, misalnya
   `pace_final/part20_k2x.py`, dan harus lolos gate parity terhadap kode lama.
5. **Antrean GPU.** Satu job GPU per waktu (`gpu_idle` seperti di `sm13_sm14_chain.sh`). Job CPU boleh jalan saat GPU sibuk
   dengan `nice -n 19` dan `OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4`. **X9 hanya boleh jalan saat tidak ada
   job CPU berat lain.** Kalau ada job PART sebelumnya yang masih berjalan, jangan diganggu; antrekan setelahnya.
6. **Data.** Jangan membuat atau mengganti data. File atau logit yang hilang = BLOCKED untuk eksperimen terkait saja, dengan
   daftar file dan estimasi biaya untuk melengkapinya. Jangan menjalankan GPU untuk melengkapi logit yang hilang tanpa
   keputusan peneliti, kecuali eksperimen itu memang eksperimen GPU di prompt ini (X5, X6, X9).
7. **Pelaporan.** Setiap tabel memuat ACC, AUROC, dan H, tidak hanya H. Setiap klaim punya CI dan jumlah menang/kalah.
   Hasil negatif dilaporkan sama lengkapnya dengan hasil positif. Jangan menulis PASS/COMPLETE tanpa berkas bukti.
8. **Encoding dan commit.** LF saja (`grep -c $'\r'` sebelum commit). Commit dan push setelah setiap stage. Laporan per stage
   ringkas; detail di file.

## 2. Definisi bersama (dibekukan)

- **Unit pairing:** benchmark × stream OOD × seed. Domain dalam satu stream tetap satu trajectory.
- **CI95:** cluster bootstrap atas stream, B = 10000, seed bootstrap 0 (`analysis.boot`). IN-C konfirmatori = 5 stream
  (Places365 = dev, hanya deskriptif). LAION-C = 6 stream. LAION-C int 1 = 6 stream.
- **Near-OOD:** `ssb_hard`, `ninco`. **Far-OOD:** `textures`, `inaturalist`, `sun`, dan `places365` (Places365 IN-C hanya
  deskriptif). Agregat near/far = rata-rata unit di kelompok itu.
- **Holm** atas keluarga konfirmatori PART 20 di §4 (X1-R1 IN-C, X1-R1 LAION, X3-R1 IN-C, X3-R1 LAION, X7-R1,
  X15-R1 IN-C, X15-R1 LAION).
  Semua aturan lain deskriptif atau eksploratif dan diberi label.
- **K2 default:** `posthoc.K2G(rho=0.9, eps=1e-6, mode="affine")` pada fitur rekonstruksi `feat(L) = (L − B) W⁺ᵀ`.
- **Sumber logit:** PO_LR (F) `outputs.npz` per stream/seed/domain di disk 5080 (`$VRDD_WORK_ROOT/DOCO_SM/runs/...`) dan
  DINOv2 cache yang dipakai `tables_part2.py`. K2 tidak memberi umpan balik ke prompt update, jadi replay valid (lihat
  PART 11 closure).

## 3. Eksperimen

### X0. Audit artefak dan gate (CPU, wajib pertama)

1. Inventaris logit PO_LR, A0, DINOv2 untuk: IN-C 6 stream × 3 seed × 15 domain, LAION-C int 3 6 × 3 × 6, LAION-C int 1
   (SM15 stage 2) 6 × 3 × 6, dan label known/unknown + batch_idx. Tulis `20_part20/X0_INVENTORY.json`.
2. **G-parity-K2:** `part20_k2x` dengan konfigurasi default mereproduksi `01_main` M2 dan M5 per domain, max |ΔH| ≤ 1e-9.
3. **G-parity-pop:** populasi P1, P2, P6, P7 dari `part20_k2x` mereproduksi `04_population/population_ablation.csv`
   (≤ 1e-6).
4. **G-parity-mode:** mode mean dan std mereproduksi `11_calibration` C1 dan C2 (≤ 1e-6).
5. **G-int1:** PACE LAION-C int 1 hasil replay mereproduksi angka SM15 (73,06 / 86,75 / 79,02, ≤ 0,01).
Gagal gate = HARD FAIL untuk eksperimen yang bergantung padanya.

### X1. Sweep komposisi referensi λ (CPU, P0)

Tujuan: uji kausal bahwa komposisi populasi kalibrasi menentukan gain deteksi, dan bahwa pusat dan skala bekerja di kelompok
OOD yang berbeda.

- Sistem: F (PO_LR), DINOv2 off. Benchmark: IN-C dan LAION-C int 3. Seed 1–3.
- Per batch, bentuk populasi referensi berukuran tetap **n = 24**: `k` sampel true-known dan `n − k` true-unknown, dipilih
  acak tanpa pengembalian di dalam masing-masing kelompok (RNG `numpy.random.default_rng(seed_bootstrap=0 + hash unit)`,
  dicatat). `k ∈ {0, 3, 6, 9, 12, 15, 18, 21, 24}`, λ = k/24.
- Kalau batch kekurangan sampel di salah satu kelompok: pakai sebanyak yang ada dan isi sisa dari kelompok lain, catat
  frekuensinya per λ (`fallback_rate`). Jangan membuang batch.
- Tiga varian:
  - **V-aff:** μ dan σ dari populasi λ.
  - **V-mu:** μ dari populasi λ, σ dari seluruh batch (default).
  - **V-sd:** σ dari populasi λ, μ dari seluruh batch (default).
  EMA ρ = 0,9 untuk μ dan σ masing-masing, seperti `K2G`.
- Sensitivitas (deskriptif): n = 16 untuk V-aff saja.
- Output: `20_part20/X1_lambda_sweep.csv` (per unit × λ × varian: ACC, AUROC, H, fallback_rate) dan
  `X1_summary.csv` (per benchmark × kelompok near/far × varian: rata-rata, CI). Figur `F20_1_lambda.pdf/png`: ΔAUROC vs λ,
  panel near dan far, tiga varian.

### X2. Dekomposisi P1 − P2 (CPU, P0)

- Untuk mode `affine`, `mean`, `std`: hitung P1 (all-target) dan P2 (routed-known, mask routing DOCO) per unit.
- Dua sistem: ViT-only (F+K2) dan PACE penuh (F+K2+DINOv2, fusi `tables_part2`).
- Laporkan ΔACC, ΔAUROC, ΔH (P1 − P2) per benchmark × near/far × mode × sistem, dengan CI dan menang/kalah.
- Tambahan deskriptif: C0–C4 E11 per OOD dengan CI 3 seed (sekarang hanya rata-rata).
- Output: `X2_decomposition.csv`, tabel `X2_TABLE.md`.

### X3. Regresi mekanisme (CPU, P0)

- Data: `06_mechanistic/mechanism_diagnostics.csv` (PACE, F → F+K2) dan `10_k2_plugin/k2_plugin_mechanism.csv`
  (OSTTA, EATA-UniEnt, DOCO). Kalau kolom yang dibutuhkan tidak ada di file plug-in, hitung dari dump logit plug-in; kalau
  dump tidak ada, BLOCKED untuk bagian plug-in saja.
- Model per benchmark: `ΔAUROC_domain = β_A · A_mean + β_off · ‖μ_mix − μ_known‖ + efek tetap (stream × seed)`.
  Variabel distandardisasi dalam stream-seed. CI β dari cluster bootstrap atas stream.
- Laporkan juga korelasi dalam stream dan jumlah stream-seed dengan tanda sesuai prediksi.
- Output: `X3_regression.csv`, `X3_TABLE.md`, figur `F20_3_within_stream.pdf/png` (scatter terdemean, garis regresi).

### X4. Distribusi energi dan pair-flip (CPU, P0)

- Untuk P0, P2, P1, P7 (F, DINOv2 off) dan PACE penuh vs F+DINOv2: energi known dan unknown per near/far.
- Metrik: kuantil 10/50/90 energi known dan unknown, overlap (koefisien Bhattacharyya pada histogram 100 bin yang sama),
  AUROC, dan pair transitions `posthoc.pair_transitions` (CC, WC, CW, WW, net fraction) per near/far.
- Jangan memakai selisih rata-rata energi sebagai bukti utama.
- Output: `X4_energy.csv`, `X4_pairs.csv`, figur `F20_4_energy.pdf/png` (histogram per near/far × populasi).

### X5. Baseline terkuat dengan P1 (GPU, P0)

Tujuan: menjawab "apakah baseline lain juga naik kalau diberi P1".

- Metode: UniEnt (EATA-UniEnt), DPCore, OSTTA. Benchmark: IN-C dan LAION-C int 3. Seed 1.
- Satu-satunya perubahan: normalisasi input P1 (`Normalize(0.5, 0.5)`) sesuai checkpoint ViT. Konfigurasi native lain
  tidak diubah. Statistik atau prototipe source yang diturunkan dari citra source dihitung ulang dengan transform P1 lewat
  jalur kode native metode itu, dan didokumentasikan. Kalau metode tidak punya titik injeksi transform yang bersih, BLOCKED
  dengan alasan dari kode.
- Pakai wrapper read-only `k2_plugin/run_native_logits.py` (atau turunan baru) supaya logit di-dump. Gate wrapper: native
  tanpa P1 lewat wrapper baru == hasil PART 18 pada `places365 / gaussian_noise` (log identik atau |Δ| ≤ 1e-6).
- Setelah itu, CPU: K2 plug-in di atas logit P1 (momen sumber dihitung ulang dengan P1, seperti `source_moments.py`).
- Laporkan per metode: native, native+P1, native+P1+K2; skor native dan energy.
- Output: `21_baselines_p1/` (per domain, summary, `TABLE_BASELINES_P1.md`), runtime GPU aktual.

### X6. Unknown ratio, seed 2 dan 3 (GPU, P1)

- Ulangi E5A (A7 untuk r > 0,5) untuk seed 2 dan 3 pada r ∈ {0,10; 0,25; 0,75; 0,90}. r = 0,50 seed 2–3 diambil dari main
  run (gate: harus identik dengan `01_main`).
- Arm GPU: A0 (DOCO+P1) dan PO_LR (F). Arm replay CPU: F+K2 all-target, F+K2 routed-known, PACE penuh (S1/S2 seperti A8,
  DINOv2 cache dipakai ulang; inferensi baru hanya untuk sampel yang belum ada, dicatat).
- List sampel harus identik dengan seed 1 (sha256 per list). Prompt init mengikuti seed.
- Gate per sel: PO_LR batch 0 == cache P1 baru, 15/15 domain COMPLETE.
- Output: `22_ratio_seeds/` dan update gabungan 3 seed untuk semua rasio.

### X7. Populasi kalibrasi di LAION-C int 1, held-out (CPU, P1)

- Replay P0–P7 (definisi sama dengan E4) pada logit PO_LR LAION-C int 1 dari SM15 stage 2, seed 1–3.
- Data ini tidak pernah dipakai untuk memilih parameter PACE, jadi ini uji held-out.
- Output: `23_laion_i1_population/` (per domain, summary, tabel).

### X8. K2 diagonal vs kovarians penuh pada PACE (CPU, P1, analisis)

- Arm pada F (PO_LR) dan PACE penuh: K2-diag (default), FC (estimator dan file source 30k yang sama persis dengan SM15,
  hash dicek), FCDIAG.
- Ini baris analisis. Sistem PACE di naskah tidak berubah.
- Laporkan per near/far dan per benchmark (IN-C, LAION int 3, LAION int 1) dengan CI, ditambah biaya CPU per batch.
- Output: `24_fc_analysis/`.

### X9. Efisiensi bersih (GPU kosong, P0)

1. **Cek jalur kode K2.** Bandingkan implementasi K2 di jalur PACE ViT-only dan PACE penuh pada `online/pace_online.py`:
   device, dtype, numpy vs torch, dan urutan operasi. Jelaskan kenapa PACE penuh tidak kena rebutan thread OpenBLAS kalau
   kodenya sama. Tulis temuan sebelum mengukur.
2. Ukur ulang A3 (empat konfigurasi: DOCO+P1, PACE ViT-only, DOCO+DINOv2, PACE penuh) dengan
   `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1` untuk **semua** konfigurasi, protokol sama dengan A3
   (3 ulangan, Latin square, warm-up batch 0, reset peak per batch).
3. Kalau tabel efisiensi baseline (`BASELINES_18/TABLE_EFFICIENCY_5080.md`) dinormalisasi terhadap Tent, ukur ulang Tent
   dengan setting yang sama.
4. Tabel lama tetap disimpan. Baris TRIADE yang COMPOSED tidak boleh masuk tabel paper sebagai pengukuran.
- Output: `25_efficiency_rerun/` dan amandemen `A20-eff` (dicommit sebelum mengukur).

### X10. Output paper (CPU, P1)

- Tabel: T5 diperluas (P0–P7 dengan CI, near/far), T-mekanisme (X1, X2, X3), T-baseline-P1 (X5), T-efisiensi (X9),
  T-ratio 3 seed (X6), T-held-out (X7), T-post-hoc (X15), T-pesaing OSTTA (X12), T-encoder-setara baseline (X13).
- Figur: F20_1, F20_3, F20_4, ratio 3 seed, FC vs diag.
- `CLAIMS_LEDGER.md`: setiap kalimat klaim yang boleh ditulis di naskah, dengan angka, CI, file sumber; dan daftar klaim
  yang **tidak** didukung (misalnya "full batch optimal", "shared-shift recovery", "persistent optimizer sumber gain F").

### X11. Pilot asymmetric shift (GPU, P2, opsional)

Hanya kalau X0–X10 selesai dan peneliti menyetujui. Skenario dan aturan ditulis di amandemen terpisah sebelum dijalankan.
Jangan mulai tanpa persetujuan.

### X12. Pesaing OSTTA terdekat: LU-OSTTA dan PAF-KIP (GPU, P0)

- LU-OSTTA (Rafi dkk., WACV 2026, `https://github.com/takihasan/LU-OSTTA`) **wajib**. PAF-KIP (Lee dkk., BMVC 2025,
  `https://github.com/powerpowe/PAF-KIP-OSTTA`) kalau port memungkinkan.
- Langkah 1 (CPU, sebelum GPU): audit kode resmi. Catat backbone, dataset, dan konfigurasi yang didukung; parameter yang
  diadaptasi; skor OOD native; pemakaian sampel unknown (untuk gradien atau tidak). Tulis `26_ostta_competitors/AUDIT.md`.
- Kalau kode resmi tidak mendukung ViT-B/16 ImageNet: port minimal (backbone, loader, evaluator) ke harness native PART 18
  **tanpa** mengubah loss, filter, atau hiperparameter metode. Setiap baris yang diport dicatat. Kalau port membutuhkan
  keputusan metodologis (misalnya hiperparameter yang hanya ada untuk CIFAR), catat BLOCKED-METHOD dan berhenti untuk
  metode itu; jangan mengarang nilai.
- Jalankan native (A0, tanpa P1) dan, kalau X5 berhasil untuk metode lain, juga dengan P1. IN-C dan LAION-C int 3, seed 1.
- K2 plug-in di atas logit yang di-dump (CPU), dengan gate G-head dan G-lin seperti PART 10. Kalau metode mengadaptasi head
  atau output tidak linear terhadap fitur, K2 plug-in BLOCKED dengan alasan dari kode.
- Output: `26_ostta_competitors/` (audit, per domain, summary, tabel), runtime GPU aktual.

### X13. Fusi DINOv2 pada baseline eksternal (CPU, P1)

- Dari logit native PART 10 (OSTTA, EATA-UniEnt, DOCO) dan cache DINOv2 yang sama dengan PACE: terapkan fusi PACE persis
  (`tables_part2`: cls = rata-rata log-softmax, det = RunningZ energi ViT + RunningZ energi DINOv2, EMA 0,99, batch lalu).
- Sel per metode: M, M+DINO, M+K2, M+K2+DINO. Skor native dan energy.
- Gate: DOCO+DINO dari jalur ini == M4 untuk DOCO+P1 bila diberi logit DOCO+P1 (≤ 1e-9), untuk membuktikan fungsi fusi sama.
- Output: `27_baseline_dino/`.

### X14. K2 pada backbone kedua (CPU, P1)

- Terapkan K2 (populasi all-target dan routed tidak berlaku; pakai all-target) pada logit DINOv2-L frozen (M3), dengan fitur
  rekonstruksi `(L − b) W_D⁺ᵀ` dari head linear resmi DINOv2. Momen sumber dari 300 gambar sumber yang sama
  (`source300_list.csv`) lewat DINOv2 dengan transform resminya.
- Gate G-lin seperti PART 10 (residual relatif ≤ 1e-4). Gagal = BLOCKED.
- Laporkan M3 vs M3+K2, per near/far, IN-C dan LAION-C int 3.
- Output: `28_k2_second_backbone/`.

### X15. Kontrol post-hoc: apakah K2 hanya trik skor? (CPU, P0)

Semua pada logit F (PO_LR) yang sama, DINOv2 off, 3 seed, IN-C dan LAION-C int 3:

| Arm | Isi |
|---|---|
| S-E | Energy (F, tanpa K2) |
| S-MSP | Max softmax probability |
| S-ML | Max logit |
| S-ET | Energy dengan temperature global T; T dipilih di stream dev (IN-C Places365 seed 1) dari grid {0,25; 0,5; 0,75; 1; 1,5; 2; 3; 4} lalu dibekukan |
| S-RZ | RunningZ pada skor energy saja (EMA 0,99, batch lalu, sama dengan fusi PACE), tanpa kalibrasi fitur |
| S-BC | Centering fitur dengan rata-rata batch EMA, tanpa statistik sumber dan tanpa skala |
| S-K2 | K2 default (PACE) |

- Klasifikasi tetap dari logit F untuk semua arm kecuali S-BC dan S-K2 (yang mengubah fitur).
- Laporkan ACC, AUROC, H per near/far, dengan CI dan menang/kalah, serta S-K2 − arm terbaik lainnya.
- Output: `29_posthoc_controls/`.

### X16. Sensitivitas statistik K2 (CPU, P1)

- Sub-batch: hitung momen K2 per sub-batch 16 dan 32 (EMA diperbarui per sub-batch), trajectory prompt tetap dari batch 64.
  Beri label jelas: ini sensitivitas statistik kalibrasi, bukan uji batch size adaptasi.
- Jumlah gambar sumber untuk momen sumber: 50, 100, 300 (subset bersarang dari `source300_list.csv`, urutan tetap), 3 subset
  acak untuk 50 dan 100.
- Output: `30_k2_sensitivity/`.

### X17. Stream non-iid dan rasio dinamis (GPU, P2, opsional)

Hanya setelah X0–X16 selesai dan peneliti menyetujui:
- Non-iid: urutan kelas known dalam domain mengikuti protokol Dirichlet (α ditetapkan di amandemen sebelum run).
- E5B: rasio unknown berubah per blok domain seperti spesifikasi PACE_FINAL_SPEC E5B, termasuk urutan terbalik.
Arm: DOCO, F, F+K2 all-target, F+K2 routed-known. Kalau tidak dijalankan, catat sebagai keterbatasan di `CLAIMS_LEDGER.md`.

## 4. Aturan keputusan (dibekukan sebelum angka)

| ID | Aturan | Status |
|---|---|---|
| X1-R1 | V-aff: ΔAUROC(λ=0) − ΔAUROC(λ=1) > 0 dengan CI bawah > 0, **dan** Spearman(λ, ΔAUROC rata-rata) ≤ −0,8, pada benchmark itu | Konfirmatori (IN-C, LAION terpisah) |
| X1-R2 | Disosiasi: rentang V-mu (λ0 − λ1) di far > di near, dan rentang V-sd di near > di far; selisih kelompok dengan CI tidak memuat 0 di IN-C, tanda sama di LAION | Deskriptif-kuat |
| X2-R1 | Tanda P1 − P2 untuk ΔAUROC per mode dilaporkan; tidak ada ambang lolos | Deskriptif |
| X3-R1 | β_A < 0 dan β_off > 0, keduanya dengan CI tidak memuat 0, pada benchmark itu | Konfirmatori (IN-C, LAION terpisah) |
| X3-R2 | Tanda β sama pada ≥ 2 dari 3 metode plug-in | Eksploratif |
| X5-R1 | PACE (3 seed) tetap H tertinggi terhadap setiap baseline+P1 dan baseline+P1+K2 | Deskriptif, dilaporkan apa adanya |
| X6-R1 | All-target − routed-known (3 seed): CI bawah > 0 di setiap r ≤ 0,50 | Deskriptif-kuat |
| X7-R1 | LAION int 1: P1 − P2 ΔH > 0 dengan CI bawah > 0 dan ≥ 24/36 unit menang | Konfirmatori |
| X8-R1 | Tanda efek FC − diag per near/far dilaporkan | Deskriptif |
| X12-R1 | PACE (s1) vs LU-OSTTA dan PAF-KIP native: ΔH dengan CI dan menang/kalah; K2 plug-in di atas pesaing: ΔH dengan CI | Deskriptif, dilaporkan apa adanya |
| X13-R1 | M+K2+DINO vs M+DINO untuk setiap metode: tanda ΔH dan CI | Eksploratif |
| X14-R1 | M3+K2 − M3: ΔAUROC > 0 dengan CI bawah > 0 di IN-C | Eksploratif |
| X15-R1 | S-K2 − max(S-ET, S-RZ, S-BC) pada AUROC > 0 dengan CI bawah > 0, pada benchmark itu | Konfirmatori (IN-C, LAION terpisah) |
| X16-R1 | Perubahan ΔH K2 pada sub-batch 16 dan sumber 50 gambar dilaporkan; tidak ada ambang | Deskriptif |

Aturan ini tidak boleh diubah setelah angka terkait terlihat. Kalau hasil berlawanan dengan prediksi, laporkan sebagai
hasil, jangan diulang dengan setting lain.

## 5. Urutan eksekusi

1. Sync `setup-5080`, `source online/env_p11.sh`, cek GPU dan job berjalan.
2. Tulis dan commit PREREG + `amendment_A20` (+ `A20-eff`).
3. CPU: X0 → X15, X1, X2, X3, X4 → X12 langkah 1 (audit kode) → X7, X8, X13, X14, X16 → X10.
4. GPU (paralel dengan CPU, satu job per waktu): X9 (saat CPU tidak sibuk) → X5 → X12 → X6 → X17 (hanya dengan
   persetujuan).
5. Kalau waktu GPU tidak cukup untuk semuanya sebelum 20 Januari 2027, urutan yang dikorbankan: X17, lalu PAF-KIP di X12,
   lalu rasio 0,75 dan 0,90 di X6. X15, X5, dan LU-OSTTA di X12 tidak boleh dikorbankan.
6. Setelah setiap stage: commit, push, laporan ringkas.

## 6. Laporan per stage

- Jumlah unit COMPLETE / FAILED / BLOCKED.
- Hasil utama dengan ACC / AUROC / H, CI, menang/kalah.
- Status aturan §4 yang terkait, termasuk yang gagal.
- Temuan negatif.
- Lokasi file dan hash commit.
- GPU-jam aktual.
- Keputusan yang dibutuhkan dari peneliti.

## 7. Kriteria selesai

Semua aturan §4 punya status dengan berkas bukti, X10 lengkap, `CLAIMS_LEDGER.md` ter-commit, dan tidak ada eksperimen
BLOCKED yang dihitung sebagai selesai. Ringkasan akhir di `PACE_FINAL/20_part20/SUMMARY.md`.
