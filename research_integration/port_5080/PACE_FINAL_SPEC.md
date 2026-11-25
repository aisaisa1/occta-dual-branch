# PACE final experiment spec (verbatim dari peneliti, 2026-11-25)

Dipakai bersama `PART5_5080_PROMPT.md`, yang memuat fakta audit 3060, konflik C1–C8, peta reuse, dan tier GPU.
Kalau keduanya bertentangan pada butir yang disebut eksplisit di prompt, prompt yang diikuti.

---

TUGAS: AUDIT, BANGUN, DAN JALANKAN SELURUH EKSPERIMEN FINAL PACE DI RTX 5080

PERAN
Bertindak sebagai research engineer dan reviewer konferensi computer vision A/A*. Bangun eksperimen reproduksibel untuk membuktikan novelty, mekanisme, performa, efisiensi, dan keterbatasan PACE. Gunakan bahasa Indonesia untuk laporan. Kerjakan langsung, jangan berhenti setelah membuat rencana.

ATURAN UTAMA
1. Audit repository, dataset, checkpoint, dan hasil lama sebelum mengubah kode.
2. Gunakan implementasi aktual DOCO/PACE/TRIADE. Jangan menulis ulang metode dari asumsi.
3. Jangan mengubah hasil lama atau mencampurkan eksperimen RTX 3060 dengan RTX 5080.
4. Semua baseline memakai data, urutan, seed, dan evaluasi identik.
5. Ground-truth target DILARANG masuk routing, adaptasi, EMA, optimizer, atau pemilihan parameter.
6. Label boleh digunakan untuk evaluasi dan oracle diagnostik offline yang ditandai jelas.
7. Gunakan cache dan reuse hanya jika identitas lintasan adaptasi telah dibuktikan.
8. Semua parameter utama dikunci sebelum eksperimen konfirmatori baru.
9. Jangan melakukan cherry-picking seed, domain, atau checkpoint.
10. Jangan mengklaim PASS/COMPLETE tanpa bukti berkas dan validasi.
11. Jangan meminta konfirmasi untuk pekerjaan yang bisa ditentukan dari repo. Jika ada konflik metodologis kritis, catat BLOCKED dan hentikan hanya eksperimen terkait.
12. Hemat token: laporan ringkas per stage, detail disimpan dalam file.

==================================================
A. LINGKUNGAN DAN PARAMETER
==================================================

Mesin:
- OS: Ubuntu
- GPU: NVIDIA RTX 5080
- Root dataset kandidat:
  /media/aisya/Data/Dual Branch/data/
- Workspace kandidat: ~/dualbranch
- Deteksi path repository, venv, CUDA, PyTorch, dan checkpoint secara otomatis.

Model:
- Backbone: ViT-B/16
- Dimensi fitur/prompt: 768
- Visual prompt: 8 token
- Classifier: 1000 kelas ImageNet
- Backbone dan classifier frozen
- Encoder tambahan: DINOv2-L/14, frozen
- Jumlah prompt PACE: 1
- Jumlah prompt TRIADE: 2 (sesuai kode asli)

Parameter adaptasi:
- DOCO routing dan objective: identik baseline
- Source reference: 300 sampel
- beta similarity loss: 0.5
- Optimizer: AdamW
- F persistent AdamW: aktif/nonaktif per arm
- Gamma PACE: 6.5
- EMA rho K2: 0.9
- Learning rate dasar eta: baca konfigurasi asli
- AdamW betas, epsilon, weight decay: baca kode
- Steps adaptasi, threshold routing, K-means, queue:
  baca kode dan kunci
- Fusion cls/det alpha: baca kode asli
- Inisialisasi EMA dan statistik sumber: baca kode

Dataset utama:
- ImageNet-C, severity 5
- LAION-C, level dan korupsi sesuai protokol terverifikasi
- 15 domain berurutan per stream bila tersedia
- OOD: Places365, SUN, Textures, iNaturalist,
  SSB-Hard, NINCO
- 5000 known + 5000 unknown/domain pada protokol utama
- Unknown ratio default: 50%
- Batch size: 64
- Seed: [1,2,3]
- Stream: 1 sumber OOD × 15 domain × 1 seed
- Pertahankan state sepanjang 15 domain
- Reset hanya sebelum stream independen
- Domain boundary tidak digunakan untuk mengubah adaptasi
- Periksa drop_last, jumlah batch, class mapping,
  sampling, dan urutan korupsi dari runner asli

Jika ada nilai di atas tidak sesuai implementasi yang menghasilkan hasil terdahulu, laporkan perbedaan dan gunakan konfigurasi asli untuk reproduksi. Jangan mengubahnya diam-diam.

==================================================
B. E0 — AUDIT WAJIB SEBELUM FULL RUN
==================================================

E0.1 Tentukan posisi K2 yang sebenarnya:
- embedding dimensi 768 sebelum classifier; atau
- logit dimensi 1000 setelah classifier.
Identifikasi rumus, file, fungsi, dan baris kode.
Jangan menyebut embedding calibration jika yang dikoreksi logit.

E0.2 Audit mean/std source dan target:
- sumber sampel, ruang fitur, EMA, epsilon,
  inisialisasi, update timing, dan penggunaan unknown.

E0.3 Audit DINO:
- checkpoint dan hash
- head 1000 kelas beserta asal pembuatannya
- normalisasi input dan logit
- rumus fusion klasifikasi dan deteksi
- apakah DINO benar-benar tanpa adaptasi target.

E0.4 Audit DOCO:
- routing, loss, beta, batch steps, reset AdamW,
  prompt initialization, dan output parity.

E0.5 Audit continual:
- kapan prediksi dibuat terhadap optimizer update
- kapan EMA berubah
- state yang dibawa lintas domain
- tidak ada label leakage/future leakage.

E0.6 Audit data dan hardware:
- manifest jumlah file, sample ID, label mapping
- dataset decodable, duplicate IDs, korupsi
- GPU, CUDA, torch, dependencies
- peak VRAM pada smoke test.

E0.7 Validasi metrik:
- known ACC
- AUROC dengan skor lebih tinggi = known
- H=2*ACC*AUROC/(ACC+AUROC)
- hitung H per domain dahulu, baru agregasi
- uji pada contoh sintetis.

Output audit:
00_protocol/
  implementation_audit.md
  frozen_config.yaml
  dataset_manifest.csv
  source_reference_manifest.csv
  environment.json
  parity_report.json
  execution_graph.json
  audit_status.json

HARD FAIL untuk K2 tidak jelas, head DINO tidak valid, parity gagal, label leakage, atau dataset tidak sesuai.

==================================================
C. E1 — MAIN RESULTS
==================================================

Arm:
M0 = Source-only ViT
M1 = DOCO
M2 = PACE core (F+K2)
M3 = DINOv2 frozen
M4 = DOCO+DINO
M5 = PACE+DINO
M6 = TRIADE+DINO
M7 = TRIADE+K2+DINO

Jalankan benchmark terverifikasi:
- ImageNet-C dan LAION-C
- 6 sumber OOD
- 15 domain per stream
- seed 1,2,3

Metrik:
ACC, AUROC, H, mean±SD, runtime/domain,
peak allocated/reserved VRAM, optimizer steps.

Perbandingan utama:
M2-M1, M5-M4, M5-M7, M7-M6.

Jangan gunakan M5-M1 untuk mengklaim seluruh
kenaikan berasal dari mekanisme PACE.

==================================================
D. E2 — FULL FACTORIAL ABLATION
==================================================

F = persistent AdamW + gamma 6.5
K2 = kalibrasi sesuai implementasi asli
D = frozen DINO fusion

Arm F,K2,D:
A000 = 0,0,0
A100 = 1,0,0
A010 = 0,1,0
A110 = 1,1,0
A001 = 0,0,1
A101 = 1,0,1
A011 = 0,1,1
A111 = 1,1,1

Dataset dan seed sama dengan E1.
Lengkapi terutama A010.

Hitung:
- conditional gain setiap komponen
- interaksi F×K2, F×D, K2×D
- interaksi tiga komponen jika desain lengkap
- ACC, AUROC, H
- per seed, per OOD, per domain.

==================================================
E. E3 — OPTIMIZER FACTORIAL
==================================================

K2=OFF, DINO=OFF, objective DOCO identik.

O0: AdamW reset, LR=eta
O1: AdamW persistent, LR=eta
O2: AdamW reset, LR=6.5*eta
O3: AdamW persistent, LR=6.5*eta

Tambahan:
O4: AdamW reset, LR terbaik pada DEV
O5: AdamW persistent, LR terbaik pada DEV

Grid LR multiplier DEV untuk kedua mode:
[1,2,4,6.5,8,10]
Jangan memilih LR menggunakan test benchmark.

Catat per batch:
- norm gradien
- norm delta prompt
- norm momen pertama/kedua
- cosine gradien t vs t-1
- optimizer step index
- routing accepted/rejected
- loss, NaN, state reset
- ACC/AUROC per domain.

Tujuan:
Pisahkan efek persistent optimizer dari LR tuning.

==================================================
F. E4 — CALIBRATION POPULATION
==================================================

Gunakan F=ON, DINO=OFF, gamma=6.5,
rho=0.9. Hanya populasi statistik yang berubah.

P0: tanpa K2
P1: statistik seluruh target (PACE)
P2: routed-known saja
P3: routed-rejected saja
P4: random dengan N sama seperti routed-known
P5: random all-target subset dengan N sama P2
P6: true-known only (ORACLE OFFLINE)
P7: true-unknown only (ORACLE OFFLINE)

P4 dan P5 gunakan definisi sampling yang berbeda
dan dokumentasikan secara eksplisit.
P6/P7 tidak boleh memakai label untuk adaptasi
yang diklaim unlabeled; hanya evaluasi diagnostik.

Jika N<2 atau statistik degenerat:
gunakan fallback yang telah ditentukan,
catat frekuensinya, jangan diam-diam membuang batch.

Perbandingan:
P1-P2, P1-P5, P1-P0.
Ukur ACC/AUROC/H, effective sample count,
mean/std, shift, routing contamination.

Ini eksperimen novelty utama PACE.

==================================================
G. E5 — UNKNOWN RATIO
==================================================

Ratio unknown:
[0,0.10,0.25,0.50,0.75,0.90]

Arm:
DOCO
F-only
F+K2 all-target
F+K2 routed-known

E5A: rasio tetap sepanjang stream.
E5B: rasio berubah per blok domain:
[0.10,0.25,0.50,0.75,0.90]
masing-masing 3 domain; uji urutan kebalikannya.

Usahakan 10000 sampel/domain.
Jika data unik tidak cukup, gunakan subset
tanpa replacement dan catat N aktual.
Jangan memaksa jumlah dengan duplikasi tanpa laporan.

Untuk rasio 0%, AUROC tidak terdefinisi.
Laporkan ACC dan N/A untuk AUROC/H.
Jangan membuat angka AUROC sintetis.

Output:
ACC, AUROC, H, source-target discrepancy,
known/unknown mean, effective sample count,
kalibrasi A/c, routing error.

==================================================
H. E6 — MECHANISTIC ANALYSIS
==================================================

Gunakan artefak E1-E4, hindari rerun GPU
bila data sebelum/sesudah K2 telah tersimpan.

E6A Feature:
D_mu=||muT-muS||2/sqrt(d)
D_sigma=||sigmaT-sigmaS||2/sqrt(d)
norm perubahan fitur, A, c,
covariance/correlation, known vs unknown.
Jika K2 bekerja pada logit, gunakan dimensi
dan terminologi logit, bukan embedding.

E6B Classification:
margin true class vs strongest competitor.
Catat Correct->Correct, Wrong->Correct,
Correct->Wrong, Wrong->Wrong.
Hitung delta margin dan delta ACC.

E6C Detection:
AUROC sebelum/sesudah K2.
Hitung jumlah pasangan known-unknown:
wrong->correct, correct->wrong, ties.
Gunakan ranking exact O(N log N) jika memungkinkan;
jangan materialisasi semua pasangan O(N^2).

E6D Population mechanism:
||mu_mix-mu_known||,
unknown ratio, delta AUROC, delta ACC.
Uji hubungan dengan ukuran efek dan CI.

Simpan logit/skor sebelum dan setelah K2
untuk sampel yang sama pada state prompt sama.

==================================================
I. E7 — DATASET CHARACTERISTICS
==================================================

Analisis:
- 15 jenis korupsi secara individual
- kelompok noise, blur, weather, digital
  sesuai kategorisasi benchmark resmi
- 6 sumber OOD secara individual
- matriks 15×6 untuk delta ACC/AUROC/H
- ImageNet-C terpisah dari LAION-C
- posisi domain dan efek riwayat adaptasi.

Failure cases:
3 kondisi delta H terbaik dan 3 terburuk,
dipilih dengan aturan tetap.
Sertakan iNaturalist-L sebagai diagnostik
tambahan karena indikasi perbedaan dual-branch.

Jangan mengklaim sifat semantik penyebab kegagalan
tanpa bukti embedding/routing/ranking.

==================================================
J. E8 — SINGLE VS DUAL BRANCH
==================================================

Bandingkan:
DOCO+DINO
PACE+DINO
TRIADE+DINO
TRIADE+K2+DINO

B0: konfigurasi native tiap metode
B1: matched backward/optimizer budget
B2: matched wall-clock budget

Jangan mengubah konfigurasi native tanpa
menamai hasilnya sebagai budget-limited variant.

Ukur:
ACC, AUROC, H
runtime/domain dan total
forward/backward time
jumlah backward, optimizer steps
parameter adaptif
peak allocated/reserved VRAM
throughput, checkpoint/state memory.

Lakukan pengukuran GPU dengan sinkronisasi CUDA
dan warm-up yang sama. Pisahkan mode sequential
dan parallel; jangan mencampur angka VRAM.

Laporkan selisih PACE-TRIADE dengan CI.
Jangan menyebut non-inferior tanpa margin
yang ditetapkan sebelum analisis.

==================================================
K. E9 — PARAMETER SENSITIVITY
==================================================

Gamma:
[1,2,4,6.5,8,10]

Rho:
[0,0.5,0.7,0.9,0.95,0.99]

Alpha classification:
[0,0.25,0.5,0.75,1]

Alpha detection:
[0,0.25,0.5,0.75,1]

Epsilon K2:
[0.1*eps_default, eps_default, 10*eps_default]

Rho=0 berarti batch-only, jika sesuai definisi EMA.
Gamma=6.5, rho=0.9 adalah titik default.

Gunakan DEV untuk pemilihan parameter.
Jika menguji sensitivitas pada test, label
sebagai eksploratif dan jangan memilih ulang
konfigurasi utama berdasarkan hasil test.

Gunakan replay output untuk alpha fusion
jika urutan normalisasi skor identik.

Hasil:
mean±SD, line plots, heatmap gamma×rho,
ACC/AUROC/H, performance degradation.

==================================================
L. E10 — CONTINUAL STABILITY
==================================================

Urutan domain:
S0: urutan resmi DOCO
S1: urutan S0 dibalik
S2: satu permutasi acak dengan seed tetap

Arm:
DOCO, PACE core, PACE+DINO, TRIADE.

Gunakan 3 seed dan 6 sumber OOD
pada dua benchmark yang valid.

Simpan performa berdasarkan posisi domain,
EMA drift, optimizer drift, routing statistics,
perubahan setelah pergantian domain.

Probe tetap boleh dipakai untuk diagnosis
tanpa feedback terhadap adaptasi.

==================================================
M. E11 — CALIBRATION ALTERNATIVES
==================================================

Dengan F=ON dan DINO=OFF:

C0: tanpa K2
C1: mean-only correction
C2: std-only scaling
C3: batch affine tanpa EMA
C4: EMA affine default rho=0.9
C5: EMA affine + shrinkage ke identitas

Shrinkage:
C_lambda(f)=(1-lambda)*f+lambda*C(f)

Lambda diagnostic:
[0.25,0.5,0.75,1.0]

Gunakan domain, seed, optimizer sama.
Catat bila alternatif tidak kompatibel dengan
jenis K2 aktual (fitur/logit).

==================================================
N. E12 — FUSION ABLATION
==================================================

Dengan F+K2 aktif:

U00: tanpa cls fusion, tanpa det fusion
U10: cls fusion saja
U01: det fusion saja
U11: keduanya

Cls:
- log-probability fusion (default)
- raw-logit averaging (kontrol)
- probability averaging (kontrol)

Det:
- raw-score averaging (kontrol)
- normalized-score fusion (default)

Alpha:
[0,0.25,0.5,0.75,1]

Analisis:
- hanya ViT benar
- hanya DINO benar
- keduanya benar
- keduanya salah
- perubahan AUROC dan margin
- source of gain setelah fusion.

Frozen DINO wajib tetap frozen.

==================================================
O. EXECUTION DAN PENGHEMATAN GPU
==================================================

1. Buat manifest semua arm dan dependency graph.
2. Temukan hasil lama yang valid dan reuse berdasarkan
   code/config/data/checkpoint hash.
3. Jalankan smoke test 1 batch, 1 domain, 1 stream.
4. Setelah PASS, antrekan full run otomatis.
5. Prioritas E1,E2,E3,E4,E6,E8.
6. Lanjut E5,E7,E9,E10,E11,E12.
7. Eksekusi sekuensial default untuk keamanan VRAM.
8. Gunakan autocast hanya jika parity tetap valid.
9. Cache frozen DINO berdasarkan image/checkpoint.
10. Reuse lintasan prompt jika K2/fusion tidak
    memengaruhi routing, loss, atau optimizer.
11. Jangan cache seluruh embedding tanpa evaluasi
    kebutuhan storage; gunakan chunked output.
12. Resume dari checkpoint dengan RNG, prompt,
    optimizer, EMA, dan posisi stream lengkap.
13. Periksa NaN/Inf, jumlah sampel, hash, dan metric
    pada akhir setiap domain.
14. Catat wall-clock aktual, bukan estimasi saja.
15. Hindari menjalankan arm identik dua kali.

Gunakan daftar pekerjaan deterministik.
Eksperimen yang BLOCKED tidak boleh dianggap selesai.

==================================================
P. STATISTIK DAN OUTPUT PAPER
==================================================

Unit pairing:
benchmark × OOD stream × seed,
dengan domain berurutan tetap satu trajectory.

Laporkan:
- mean±SD antar seed
- delta ACC/AUROC/H berpasangan
- 95% CI cluster-aware
- adjusted p-value Holm untuk hipotesis utama
- jumlah kondisi menang/kalah/tie
- efek per OOD dan korupsi
- hasil negatif dan failure cases.

Jangan memperlakukan 90 domain sebagai
90 percobaan independen.

Keluaran wajib:

CSV:
main_results_per_domain.csv
main_results_per_seed.csv
main_summary.csv
factorial_ablation.csv
optimizer_factorial.csv
population_ablation.csv
unknown_ratio.csv
mechanism_diagnostics.csv
ood_corruption_breakdown.csv
branch_efficiency.csv
parameter_sensitivity.csv
continual_stability.csv
calibration_alternatives.csv
fusion_ablation.csv
paired_statistical_tests.csv

Tabel paper:
T1 Protocol & frozen parameters
T2 Main results ImageNet-C/LAION-C
T3 Paired statistical evidence
T4 Full factorial components
T5 Calibration population ablation
T6 Single vs dual performance-cost
Appendix: seluruh sensitivity, per-dataset
results, run audit, dan konfigurasi.

Plot (PDF + PNG, siap publikasi):
F1 Heatmap 15×6 delta H, ACC, AUROC
F2 Before/after K2: margin + OOD ranking
F3 Runtime vs H dan Runtime vs AUROC
F4 Continual performance/domain position
F5 Gamma-rho sensitivity
F6 Unknown ratio vs ACC/AUROC/H
F7 Optimizer gradient/update trajectories
F8 Dataset failure analysis

Gunakan Matplotlib; font jelas, label+satuan,
legend, CI/error bar saat relevan.
Tidak menggunakan plot dekoratif.

Struktur:
PACE_FINAL_EXPERIMENTS/
  00_protocol/
  01_main/
  02_factorial/
  03_optimizer/
  04_population/
  05_unknown_ratio/
  06_mechanistic/
  07_dataset/
  08_efficiency/
  09_sensitivity/
  10_continual/
  11_calibration/
  12_fusion/
  predictions/
  checkpoints/
  runtime_logs/
  failures/
  paper_outputs/tables/
  paper_outputs/figures/

Setiap hasil wajib menyimpan:
run_id, arm, benchmark, seed, OOD, corruption,
domain_position, sample_count, ACC, AUROC, H,
runtime_sec, VRAM, config_hash, git_commit,
checkpoint_hash, status.

==================================================
Q. PELAPORAN DAN KRITERIA SELESAI
==================================================

Setelah E0, laporkan ringkas:
- temuan implementasi dan konflik
- parameter final yang dibaca dari kode
- jumlah arm/run setelah deduplikasi
- estimasi ruang disk dan biaya komputasi
- daftar PASS/BLOCKED

Setelah tiap stage:
- jumlah completed/failed/pending
- hasil utama dan temuan negatif
- perubahan terhadap hipotesis H1-H6
- lokasi file output
- langkah eksekusi berikutnya

H1: PACE vs baseline encoder-matched
H2: all-target vs known-only/matched-size
H3: persistent vs reset pada LR setara
H4: perubahan OOD pair ranking akibat K2
H5: PACE vs dual branch performance-cost
H6: karakteristik dataset dan kondisi kegagalan.

Jangan menyatakan novelty terbukti hanya karena
H-score meningkat. Setiap klaim harus memiliki
ablation dan diagnostic evidence yang sesuai.

TARGET AKHIR:
Satu folder eksperimen reproduksibel berisi
semua data, hasil statistik, tabel, figur,
audit, failure report, dan ringkasan ilmiah
yang bisa langsung digunakan untuk Results
serta Supplementary Material konferensi A/A*.

MULAI SEKARANG DARI AUDIT REPOSITORY,
LANJUTKAN KE EKSEKUSI SESUAI DEPENDENCY GRAPH.
JANGAN BERHENTI PADA PENULISAN RENCANA.
