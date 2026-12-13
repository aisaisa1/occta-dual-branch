# PREREG PART 20 (RTX 5080): mekanisme K2, keadilan baseline, penguatan statistik

Prompt: `PART20_5080_MECHANISM_FAIRNESS_PROMPT.md` (root repo). Ditulis 2026-12-13 sebelum angka X1–X17 pertama.
Bagian A dan B disalin verbatim dari prompt (§2 dan §4). Bagian C = interpretasi yang dibekukan.

# A. (verbatim §2)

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

# B. (verbatim §4)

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

## C. Interpretasi yang dibekukan (ditulis sebelum angka X1–X17 pertama)

Tidak ada angka X1–X17 yang sudah dihitung saat dokumen ini ditulis. Angka yang sudah terlihat sebelumnya (dan
tidak berubah): semua tabel PACE_FINAL 01–19 yang sudah di-commit, termasuk `04_population` (P0–P7 rata-rata per stream),
`06_mechanistic`, `10_k2_plugin`, `11_calibration`, dan SM15 stage 1–2 (`19_triade_fcs`).

### C.1 Umum
- **ΔAUROC / ΔH / ΔACC** sebuah arm K2 = metrik arm − metrik F (PO_LR, P0, tanpa K2, DINOv2 off) pada unit yang sama,
  kecuali disebut lain.
- **Rata-rata unit**: rata-rata metrik per domain di dalam (benchmark, stream, seed). Domain dalam satu stream = satu
  trajectory (state K2 / RunningZ kontinu, reset per stream-seed), sama dengan `posthoc.py`.
- **CI95 / p**: `analysis.boot` (cluster bootstrap atas stream, seed di dalam cluster, B 10000, rng 0, p dua sisi
  = 2·min(P(d*≤0), P(d*≥0)) dibatasi bawah 1/B). IN-C konfirmatori memakai 5 stream (tanpa Places365); Places365 hanya
  dilaporkan deskriptif. LAION-C int 3 dan int 1: 6 stream.
- **Menang/kalah**: dihitung atas unit stream × seed (IN-C 15, LAION 18) kecuali X7-R1 (lihat C.7).
- **Holm** (α = 0,05) atas 7 uji konfirmatori: X1-R1 IN-C, X1-R1 LAION, X3-R1 IN-C, X3-R1 LAION, X7-R1, X15-R1 IN-C,
  X15-R1 LAION. Aturan yang berbentuk konjungsi memakai p uji irisan-gabungan = max p komponen yang diuji bootstrap.
  Sebuah aturan konfirmatori LOLOS hanya jika semua syarat di §4 terpenuhi **dan** p-nya lolos Holm.

### C.2 X0
- Gate parity membandingkan dengan file `_posthoc/*.json` dan CSV PACE_FINAL yang sudah ada (keluaran `posthoc.py`
  beku), toleransi seperti §3.
- G-int1: PACE = F+K2+DINOv2 (fusi `tables_part2`) pada LAION-C int 1, rata-rata domain dan seed 1–3; dibandingkan
  dengan tabel STAGE2 SM15 (73,06 / 86,75 / 79,02), toleransi 0,01 pada pembulatan dua desimal.

### C.3 X1
- **RNG**: satu `numpy.random.default_rng(0 + crc32("<benchmark>|<stream>|<seed>|n<n>|k<k>"))` per unit dan per (n, k),
  dipakai berurutan untuk semua domain dan batch unit itu. Populasi yang sama dipakai bersama oleh V-aff, V-mu dan V-sd
  (paired antar varian). Pemilihan: `k` dari true-known batch, `n−k` dari true-unknown batch, tanpa pengembalian; kalau satu
  kelompok kurang, ambil semua yang ada lalu isi sisanya dari kelompok lain (acak, tanpa pengembalian); batch itu dihitung
  di `fallback_rate` (= fraksi batch yang memerlukan pengisian).
- Setiap varian punya state EMA sendiri (ρ 0,9, ε 1e-6; batch pertama inisialisasi). Pada V-mu, σ = EMA std seluruh batch;
  pada V-sd, μ = EMA mean seluruh batch, persis seperti default K2G. Transform: `(x − μ)/σ · σ_S + μ_S`.
- ΔAUROC(λ) = AUROC(varian, λ) − AUROC(F). Klasifikasi (ACC) dari logit K2 varian tersebut.
- **X1-R1**: d = ΔAUROC(λ=0) − ΔAUROC(λ=1) per unit (V-aff, n = 24), CI cluster bootstrap; syarat CI bawah > 0 **dan**
  Spearman(λ, rata-rata ΔAUROC per λ atas unit konfirmatori benchmark itu, 9 titik) ≤ −0,8. p Holm = p bootstrap d.
- **X1-R2**: rentang(varian, kelompok) = rata-rata ΔAUROC(λ=0) − ΔAUROC(λ=1) atas unit kelompok itu. Selisih kelompok
  V-mu = rentang_far − rentang_near (harus > 0); V-sd = rentang_near − rentang_far (harus > 0). CI dengan bootstrap
  bertingkat: stream diambil ulang di dalam near dan di dalam far secara terpisah (B 10000, rng 0). IN-C memakai far
  konfirmatori (textures, inaturalist, sun); LAION memakai far 4 stream. Syarat: CI IN-C tidak memuat 0 untuk kedua
  varian, dan tanda selisih LAION sama.
- Sensitivitas n = 16 (V-aff, k = λ·16 dibulatkan ke bawah untuk λ = k/24 grid yang sama: k16 ∈ {0,2,4,6,8,10,12,14,16})
  deskriptif saja.

### C.4 X2 / X4
- P2 untuk mode `mean` dan `std` memakai mask routing DOCO yang sama dengan P2 affine (`used` PO_LR), batch dengan < 2
  sampel routed memakai aturan fallback K2G yang sama.
- PACE penuh = fusi `tables_part2` (LOGP kelas, RunningZ energi ViT + RunningZ energi DINOv2) dengan state RunningZ
  per arm.
- X4: histogram 100 bin dengan batas bersama = [min, max] energi gabungan known+unknown per (benchmark, kelompok,
  populasi); koefisien Bhattacharyya = Σ √(p_k · p_u). Kuantil per (benchmark, near/far, populasi) atas semua sampel
  seed 1–3.

### C.5 X3
- Respons = `dauroc` per domain (F → F+K2) dari `mechanism_diagnostics.csv`; prediktor `A_mean`,
  `mu_mix_minus_mu_known`. Ketiga variabel di-z-score di dalam stream-seed (efek tetap stream × seed terserap);
  OLS tanpa intercept. CI β dari cluster bootstrap atas stream (stream diambil ulang dengan semua seed-nya, model di-fit
  ulang, B 10000, rng 0). IN-C konfirmatori = 5 stream; LAION 6 stream. p komponen = p bootstrap dua sisi; p aturan =
  max(p_A, p_off).
- Plug-in (OSTTA, EATA-UniEnt, DOCO): variabel dihitung dengan definisi yang sama dari dump logit plug-in kalau ada; kalau
  tidak ada, BLOCKED untuk bagian plug-in saja.

### C.6 X5 / X12 / X6 / X9 (GPU)
- Gate dan definisi seperti §3. Tidak ada angka GPU yang dipakai untuk memilih parameter.

### C.7 X7
- P0–P7 dengan definisi dan RNG yang sama dengan `posthoc.py` (E4).
- **X7-R1**: ΔH = H(P1) − H(P2) (F+K2, DINOv2 off). Rata-rata dan CI: cluster bootstrap atas 6 stream (18 unit stream ×
  seed). "≥ 24/36 unit menang" mengikuti konvensi SM15 stage 2 (D1, LAION int 1 juga 36 unit): unit menang = stream ×
  domain (6 × 6 = 36), ΔH dirata-rata atas seed 1–3. Lolos = rata-rata > 0, CI bawah > 0, menang ≥ 24/36, dan Holm.

### C.8 X15
- S-ET: T dipilih dengan memaksimalkan rata-rata AUROC atas 15 domain IN-C Places365 seed 1 (stream dev); seri → T
  terdekat ke 1. Skor = T·logsumexp(L/T). T beku untuk semua unit lain.
- S-RZ: `RunningZ` (EMA 0,99, statistik batch lalu) atas energi F, satu state per stream-seed.
- S-BC: `c = x − μ_t`, μ_t = EMA (ρ 0,9) rata-rata batch fitur rekonstruksi, logit = `c Wᵀ + b`; skor energi; ACC dari logit
  ini.
- S-MSP, S-ML, S-E, S-ET, S-RZ memakai ACC F.
- **X15-R1**: d = AUROC(S-K2) − max(AUROC(S-ET), AUROC(S-RZ), AUROC(S-BC)) per unit (max diambil per unit); syarat CI
  bawah > 0. p Holm = p bootstrap d.

### C.9 X16
- Sub-batch 16/32: batch 64 dipecah berurutan menjadi 4/2 sub-batch; EMA K2 (ρ 0,9) diperbarui per sub-batch dan
  transform sub-batch memakai state setelah pembaruannya (urutan sama dengan K2G).
- Sumber 50/100/300: momen sumber (μ_S, σ_S, ddof 1) dihitung ulang dari fitur rekonstruksi 300 gambar
  `source300_list.csv` lewat model sumber dengan transform P1 (jalur P1 `k2_plugin/source_moments.py`, satu forward
  ViT-B atas 300 gambar, bagian dari eksperimen ini; boleh di CPU). Subset bersarang = baris pertama 50 / 100 / 300 sesuai
  urutan file; subset acak 50 dan 100 dengan `default_rng(r)`, r ∈ {0, 1, 2}. Catatan: default PACE memakai
  `source_stats_3060.pt`; arm "300" dilaporkan terhadap default itu dan terhadap arm 300 sendiri.
- X14: momen sumber DINOv2 dari 300 gambar yang sama lewat DINOv2-L lc dengan transform resminya (forward 300 gambar,
  bagian dari eksperimen).
