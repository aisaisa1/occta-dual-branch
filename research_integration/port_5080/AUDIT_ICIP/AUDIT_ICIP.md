# AUDIT_ICIP: angka PACE (RTX 5080) untuk naskah ICIP

Tanggal audit 2026-12-08. CPU saja, tidak ada GPU, tidak ada kode metode atau baseline yang diubah.

## 0. Identitas

| Item | Nilai |
|---|---|
| Commit yang diaudit | `04fb2d0aada92f2d12ef8a664c0aef15320989c9` (`occta/setup-5080`, 2026-11-30, "PART 7 E5A r 0.75 / 0.90 …") |
| Cara baca | worktree detached terpisah, read-only; branch tidak diubah |
| Commit repo lokal (main) saat audit | `d20c05f20779957d3343882898858a11b61f2a99` |
| Skrip audit | `research_integration/port_5080/AUDIT_ICIP/audit_icip.py` (repo main, belum di-commit) |
| Keluaran | `summary_mean_std.csv`, `audit_numbers.json`, file ini |
| Referensi pembanding | angka di deck `PACE_sempro_v11.pdf` (slide 43, 50, 53, 55). Naskah ICIP sendiri tidak tersedia di mesin ini; kalau angkanya berbeda dari deck, pencocokan harus diulang. |

Aturan hitung: per seed, rata-rata makro ACC, AUROC, dan H atas semua unit (stream OOD × domain), yaitu 90 unit IN-C dan 36 unit LAION-C. Setelah itu dihitung mean ± std atas 3 seed (std sampel, ddof = 1). "all6" = 6 stream; "confirmatory" = IN-C tanpa stream dev Places365 (75 unit).

## 1. Fakta terverifikasi

### 1.1 Konfigurasi utama (per-seed per-domain tersedia)

Sumber: `research_integration/port_5080/PACE_FINAL/01_main/main_results_per_domain.csv`. Kolom `arm` M1/M2/M4/M5.

| Benchmark | Konfigurasi | ACC | AUROC | H | Cocok dengan deck |
|---|---|---|---|---|---|
| IN-C | DOCO+P1 (M1) | 65.02 ± 0.35 | 83.53 ± 0.14 | 72.73 ± 0.28 | OK |
| IN-C | PACE ViT-only = F+K2 (M2) | 66.32 ± 0.06 | 85.11 ± 0.10 | 74.20 ± 0.05 | OK |
| IN-C | DOCO+DINOv2 (M4) | 70.28 ± 0.19 | 85.55 ± 0.15 | 76.84 ± 0.18 | OK (deck hanya H) |
| IN-C | PACE penuh (M5) | 70.79 ± 0.06 | 86.54 ± 0.05 | 77.57 ± 0.05 | OK, termasuk ± |
| LAION-C | DOCO+P1 | 22.08 ± 0.92 | 60.37 ± 1.20 | 30.66 ± 1.21 | OK |
| LAION-C | F+K2 | 24.63 ± 0.21 | 63.99 ± 0.61 | 33.36 ± 0.27 | OK |
| LAION-C | DOCO+DINOv2 | 26.05 ± 0.46 | 61.96 ± 0.91 | 33.32 ± 0.67 | OK (deck hanya H) |
| LAION-C | PACE penuh | 27.40 ± 0.17 | 64.14 ± 0.53 | 35.03 ± 0.20 | OK, termasuk ± |

- Semua mean cocok dengan deck dalam toleransi 0.01. **Tidak ada selisih** (`audit_numbers.json` → `mismatch: []`).
- Std di deck (slide 43) adalah std sampel ddof = 1 atas 3 rata-rata seed. Contoh PACE IN-C: 0.065 / 0.045 / 0.045, dibulatkan 0.06 / 0.05 / 0.05.
- H "all6" memasukkan stream dev (Places365). Uji berpasangan di slide 51 memakai IN-C 5 stream confirmatory. Nilai confirmatory ada di CSV; misalnya PACE IN-C H 77.69 ± 0.05 dan DOCO+P1 72.80 ± 0.31. Pastikan naskah ICIP menyebut cakupan mana yang dipakai di setiap tabel.
- Mean M1–M7 cocok dengan `01_main/main_summary.csv` baris `avg` (selisih < 1e-6). Kolom `summary_csv_H_mean_diff` ada di CSV.

### 1.2 Ekspor ACC dan AUROC DOCO+DINOv2 (tugas 4)

| Benchmark | Cakupan | ACC | AUROC | H |
|---|---|---|---|---|
| ImageNet-C | all6 (90 unit/seed) | 70.28 ± 0.19 | 85.55 ± 0.15 | 76.84 ± 0.18 |
| ImageNet-C | confirmatory (75 unit/seed) | 70.23 ± 0.20 | 85.85 ± 0.15 | 76.90 ± 0.19 |
| LAION-C | all6 (36 unit/seed) | 26.05 ± 0.46 | 61.96 ± 0.91 | 33.32 ± 0.67 |

Sumber yang sama (M4). Nilai per seed ada di `summary_mean_std.csv`.

### 1.3 Baris ablasi (hanya mean yang ter-commit)

Sumber mean: `research_integration/port_5080/TABLES_PART2_5080.json` (`table1` = IN-C, `table2` = LAION-C, key `<arm>|avg|<metrik>`). Sel faktorial di `PACE_FINAL/02_factorial/factorial_ablation.csv` identik (selisih maks < 1e-6, kolom `factorial_cell_maxdiff`).

| Baris naskah | Arm di JSON | IN-C ACC / AUROC / H | LAION-C ACC / AUROC / H | Cocok |
|---|---|---|---|---|
| F | F (A100) | 66.25 / 83.39 / 73.46 | 24.51 / 63.25 / 33.04 | OK |
| w/o K2 | F+DINOv2 (A101) | 70.70 / 85.70 / 77.16 | 27.27 / 63.97 / 34.82 | OK |
| w/o F | DOCO+K2+DINOv2 (A011) | 70.36 / 86.23 / 77.18 | 26.26 / 62.15 / 33.64 | OK |
| w/o D-cls | F+K2+DINOv2 det-only | 66.32 / 86.54 / 74.79 | 24.63 / 64.14 / 33.40 | OK |
| w/o D-det | F+K2+DINOv2 cls-only | 70.79 / 85.11 / 76.92 | 27.40 / 63.99 / 34.53 | OK |

- Penamaan perlu dicek di naskah. "det-only" di kode berarti **kelas dari ViT saja, deteksi difusi** (`tables_part2.py`: `"F+K2+DINOv2 det-only": logsm(K1)`), jadi itu baris **w/o D-cls**. Sebaliknya "cls-only" adalah **w/o D-det**.
- Per-seed untuk baris ini **tidak ter-commit**, sehingga std tidak bisa dihitung dari repo (lihat bagian 2).

### 1.4 Closed-set (per-seed tersedia)

Sumber: `research_integration/port_5080/TABLES_PART3_5080.json` → `table3_per_seed` (3 nilai per sel; tiap nilai = rata-rata domain satu seed). Rata-ratanya sama dengan deck slide 53, semuanya OK.

| Konfigurasi | IN-C | IN-A | IN-R | IN-Sketch | IN-L | Avg |
|---|---|---|---|---|---|---|
| DOCO+P1 | 65.00 ± 0.18 | 40.03 ± 0.55 | 35.24 ± 0.41 | 27.60 ± 0.25 | 24.28 ± 2.10 | 38.43 ± 0.61 |
| F | 65.58 ± 0.27 | 40.14 ± 0.64 | 36.08 ± 0.16 | 28.49 ± 0.50 | 26.52 ± 1.17 | 39.36 ± 0.38 |
| F+K2 (PACE ViT-only) | 65.73 ± 0.27 | 40.21 ± 0.46 | 36.71 ± 0.15 | 28.89 ± 0.40 | 26.69 ± 1.20 | 39.65 ± 0.32 |
| DINOv2-L | 62.23 ± 0 | 52.20 ± 0 | 57.02 ± 0 | 59.24 ± 0 | 18.70 ± 0 | 49.88 ± 0 |
| DOCO+DINOv2 | 70.22 ± 0.11 | 51.37 ± 0.36 | 53.51 ± 0.34 | 55.55 ± 0.58 | 26.92 ± 0.98 | 51.51 ± 0.44 |
| PACE penuh | 70.33 ± 0.18 | 51.67 ± 0.39 | 55.89 ± 0.40 | 57.31 ± 0.25 | 28.28 ± 0.70 | 52.69 ± 0.19 |

- Closed-set untuk **DOCO+P1 dan F+K2 tersedia**, berlawanan dengan dugaan awal di prompt audit.
- IN-A, IN-R, dan IN-Sketch masing-masing 1 domain × 5.000 citra; std-nya hanya dari 3 seed.
- Per-domain mentah closed-set IN-C ter-commit di `port_5080/closed_runs/<tag>/<arm>/<domain>/metrics.json`, kecuali `main/A0`, yang hanya domain 00. Nilai K2 closed-set butuh logit (`outputs.npz`) yang tidak ter-commit.

## 2. Yang TIDAK ada di repo (tidak dikarang)

| Konfigurasi / benchmark | Yang ada | Yang tidak ada |
|---|---|---|
| F, w/o K2, w/o F, w/o D-cls, w/o D-det (IN-C dan LAION-C) | mean 3 seed (`TABLES_PART2_5080.json`, `02_factorial`) | nilai per seed dan per domain → std tidak bisa dihitung |
| Semua replay (K2, fusi) | metrik ringkasan | `outputs.npz` logit per sampel (di disk 5080, `$VRDD_WORK_ROOT/DOCO_SM/runs/...`, tidak ter-commit) |
| Closed-set IN-C A0 seed 1 | domain 00 saja per-domain | per-domain 01–14 (nilai per seed tetap ada di JSON) |

Cara melengkapi (CPU di 5080, tanpa GPU): jalankan ulang `tables_part2.py` dengan ekspor per seed untuk arm ablasi. Semua logit sudah ada di disk 5080, jadi tidak perlu inferensi baru.

## 3. Pengukuran runtime dan VRAM (tugas 6)

Kode: `research_integration/strong_method/run_sm8.py` (harness ViT; dipanggil lewat `port_5080/run_sm_linux.py:42`), `research_integration/port_5080/dino_list_infer.py` (DINOv2), `research_integration/port_5080/tables_part2.py` (agregasi).

**(a) Apakah `reset_peak_memory_stats` dipanggil per konfigurasi?**
- **Fakta:**
  - Dipanggil **per domain per arm**: `run_sm8.py:329`, tepat sebelum loop batch.
  - Waktu diukur `run_sm8.py:330` → `:382`; puncak dibaca `run_sm8.py:387` (`max_memory_reserved`, jadi memori *reserved* oleh caching allocator, bukan *allocated*).
  - Model dibangun sebelum reset (`run_sm8.py:265`), sehingga memori yang sudah di-reserve saat itu ikut terhitung sebagai titik awal.
  - Angka per komponen di tabel = **maksimum** atas semua run domain (`tables_part2.py:206`, `np.nanmax`). A0 dihitung dari 254 run domain, PO_LR dari 378 run domain (`TABLES_PART2_5080.json → efficiency.components.*.n_domains`).
- **Akibatnya:** angka VRAM per sistem **bukan pengukuran satu konfigurasi**:
  - "VRAM berurutan" = maks komponen;
  - "VRAM paralel" = **jumlah** puncak komponen (`tables_part2.py:233`).
  - Jadi PACE 14.50 GiB = 9.168 (PO_LR) + 5.336 (DINOv2), dua puncak dari proses terpisah yang dijumlahkan, bukan diukur bersamaan.

**(b) Apakah forward DINOv2 ikut terukur, atau lewat replay?**
- **Fakta: lewat replay.**
  - DINOv2 dijalankan terpisah dan offline: `dino_list_infer.py:94`, batch 128, 8 worker.
  - Reset puncak dan timer di `:96`; hasil `wall_s` dan `peak_reserved_gib` ditulis ke `TIMING.json` di `:102-103`.
  - Run PACE tidak menjalankan DINOv2. Fusi dihitung di CPU dari logit DINOv2 yang di-cache (`tables_part2.py:86-106`).
  - Waktu sistem = **jumlah** waktu komponen (`tables_part2.py:232`). Contoh PACE: 105.37 (PO_LR) + 0.16 (K2) + 61.09 (DINOv2) + 0.62 (fusi) = 167.24 s/domain.
  - Waktu DINOv2 diukur dengan batch 128, sedangkan cabang ViT memakai batch 64; keduanya tidak berbagi GPU dalam satu proses.

**(c) Apa yang membuat PACE ViT-only 9.17 GiB vs DOCO+P1 7.35 GiB?**
- **Fakta:**
  - Satu-satunya tensor tambahan PO_LR adalah state `PersistentAdamW` (`run_sm8.py:65-83`): `exp_avg` dan `exp_avg_sq` untuk prompt 8×768, plus salinan saat `harvest` (`:83`, dipanggil `:345`). Totalnya sekitar 4 × 6.144 float32, kira-kira 0,1 MB. Ini **tidak** bisa menjelaskan selisih 1,8 GiB.
  - Forward/backward PO_LR identik dengan DOCO, kecuali learning rate (`run_sm8.py:122-125`).
  - Data closed-set yang ter-commit (`port_5080/closed_runs/*/*/*/metrics.json`) menunjukkan puncak arm ber-routing **bervariasi per domain**: A0 5.19–8.05 GiB, PO_LR 5.13–7.55 GiB. Sebaliknya, arm `_ALL` (semua sampel, ukuran tetap 64) selalu tepat 6.223 GiB.
  - Pada closed-set, **A0 justru lebih tinggi** (maks 8.05) daripada PO_LR (maks 7.55).
  - Run kalibrasi `PACE_FINAL/08_efficiency/e8_b2_calibration.csv` mencatat PO_LR 5.27 dan 5.04 GiB.
- **Dugaan (belum diuji):**
  - Selisih 9.17 vs 7.35 kemungkinan **artefak pengukuran**, bukan tensor milik F.
  - Ukuran subset Rt yang berubah tiap batch membuat caching allocator me-reserve blok berbagai ukuran (fragmentasi). `max_memory_reserved` lalu bergantung pada riwayat run.
  - Angka yang dilaporkan adalah maksimum dari himpunan run yang berbeda (254 vs 378), sehingga sangat sensitif terhadap satu run ekstrem.
- **Saran untuk naskah:**
  - laporkan `max_memory_allocated` (atau median `reserved`) pada domain dan seed yang sama untuk A0 dan PO_LR; atau
  - tulis eksplisit bahwa VRAM adalah puncak reserved maksimum dan bahwa F tidak menambah tensor bermakna.
  - Jangan klaim "F butuh +1.8 GiB".

## 4. Ringkasan

1. Semua angka utama, ablasi, dan closed-set di deck cocok dengan file 5080 (|selisih| ≤ 0.01). Std PACE di slide 43 benar (ddof 1).
2. Std untuk baris ablasi (F, w/o K2, w/o F, w/o D-cls, w/o D-det) tidak bisa diturunkan dari repo; perlu ekspor per seed di 5080 (CPU).
3. Closed-set DOCO+P1 dan F+K2 tersedia lengkap per seed.
4. Waktu dan VRAM sistem gabungan adalah **jumlahan komponen dari proses terpisah**, bukan pengukuran end-to-end; DINOv2 diukur offline. Selisih VRAM F vs DOCO tidak berasal dari tensor F (dugaan: fragmentasi allocator dan statistik maksimum).
5. Naming "cls-only"/"det-only" di kode terbalik secara intuitif terhadap label "w/o D-…"; pastikan tabel naskah memakai pemetaan di §1.3.
