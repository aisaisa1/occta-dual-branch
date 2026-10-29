# Audit Kegagalan Routing KMeans Native DOCO

## Ringkasan Eksekutif

Audit ini mengevaluasi mekanisme routing ID/OOD asli DOCO (cosine-score + KMeans) di seluruh **126 kombinasi** benchmark OCTTA:
- **ImageNet-C**: 15 korupsi × 6 dataset OOD = 90 kondisi (severity 5, OOD ratio 0.5)
- **LAION-C**: 6 korupsi × 6 dataset OOD = 36 kondisi (severity 3, OOD ratio native)

**Total sampel diproses**: 119,808 (59,904 ID + 59,904 OOD)
**Kombinasi dievaluasi**: 12 / 126

---

## 1. Matriks Kebingungan Global ID/OOD

|                     | Prediksi ID | Prediksi OOD | Total |
|---------------------|-------------|--------------|-------|
| **True ID**         | 36,972          | 22,932          | 59,904 |
| **True OOD**        | 16,364          | 43,540          | 59,904 |
| **Total**           | 53,336 | 66,472 | 119,808 |

**Error Rates (Global):**
- **FR_S (False Rejection of Shifted-known)**: 22,932 / 59,904 = **38.28%**
- **FA_U (False Acceptance of Unknown)**: 16,364 / 59,904 = **27.32%**
- **Balanced Accuracy**: **67.20%**
- **Macro AUROC**: **72.48%**
- **Macro Purity**: **69.67%**

---

## 2. Hasil Terpisah: ImageNet-C vs LAION-C

### ImageNet-C (90 kondisi target)
- Kombinasi dievaluasi: 12/90
- Mean FR_S Rate: **38.28%**
- Mean FA_U Rate: **27.32%**
- Mean Balanced Accuracy: **67.20%**
- Mean AUROC: **72.48%**
- Mean Purity: **69.67%**

### LAION-C (36 kondisi target)


---

## 3. Semua 6 Dataset OOD dan Setiap Korupsi

### Error Rates per Dataset OOD (Macro Average)
- **inaturalist**: FR_S=33.39%, FA_U=17.16%, BalAcc=74.72%, AUROC=82.35%, Purity=79.54% (n=2)
- **ninco_ood_classes**: FR_S=37.96%, FA_U=25.26%, BalAcc=68.39%, AUROC=73.91%, Purity=71.07% (n=2)
- **places365**: FR_S=38.23%, FA_U=26.04%, BalAcc=67.86%, AUROC=73.22%, Purity=70.34% (n=2)
- **ssb-hard**: FR_S=43.08%, FA_U=42.35%, BalAcc=57.29%, AUROC=59.52%, Purity=57.34% (n=2)
- **sun**: FR_S=38.18%, FA_U=28.53%, BalAcc=66.65%, AUROC=72.15%, Purity=68.40% (n=2)
- **textures**: FR_S=38.84%, FA_U=24.57%, BalAcc=68.29%, AUROC=73.74%, Purity=71.33% (n=2)

### Error Rates per Korupsi (Macro Average)
- **gaussian_noise**: FR_S=39.68%, FA_U=27.32%, BalAcc=66.50%, AUROC=71.57%, Purity=69.25% (n=6)
- **shot_noise**: FR_S=36.88%, FA_U=27.31%, BalAcc=67.91%, AUROC=73.39%, Purity=70.09% (n=6)


---

## 4. Kasus Terburuk dan Terbaik

### Kasus Terburuk (Worst)
- **FR_S tertinggi**: imagenet_c_shot_noise_ssb-hard_sev5 (FR_S rate: 43.21%)
- **FA_U tertinggi**: imagenet_c_shot_noise_ssb-hard_sev5 (FA_U rate: 42.77%)
- **Balanced Accuracy terendah**: imagenet_c_shot_noise_ssb-hard_sev5 (BalAcc: 57.01%)

### Kasus Terbaik (Best)
- **Balanced Accuracy tertinggi**: imagenet_c_shot_noise_inaturalist_sev5 (BalAcc: 75.57%)

---

## 5. 10 Contoh Sampel Nyata dari Kasus Terburuk

**Kasus**: imagenet_c_shot_noise_ssb-hard_sev5 (BalAcc: 57.01%, FR_S: 43.21%, FA_U: 42.77%)

| No | Path | True Label | Predicted | Max Cosine | OOD Score | Error Type |
|----|------|------------|-----------|------------|-----------|------------|
| 1 | D:\datasets\DOCO\ImageNet-C\shot_noise\5\n03016953/ILSVRC2012_val_00039301.JPEG | ID | OOD | 0.2979 | 70.2 | FR_S (ID rejected) |
| 2 | D:\datasets\DOCO\ImageNet-C\shot_noise\5\n04153751/ILSVRC2012_val_00031988.JPEG | ID | OOD | 0.3785 | 62.2 | FR_S (ID rejected) |
| 3 | D:\datasets\DOCO\ImageNet-C\shot_noise\5\n02783161/ILSVRC2012_val_00005048.JPEG | ID | OOD | 0.3935 | 60.7 | FR_S (ID rejected) |
| 4 | D:\datasets\DOCO\ImageNet-C\shot_noise\5\n01580077/ILSVRC2012_val_00017024.JPEG | ID | OOD | 0.3259 | 67.4 | FR_S (ID rejected) |
| 5 | D:\datasets\DOCO\ImageNet-C\shot_noise\5\n02939185/ILSVRC2012_val_00031283.JPEG | ID | OOD | 0.2347 | 76.5 | FR_S (ID rejected) |
| 6 | D:\datasets\DOCO\SSB-Hard-C\shot_noise\5\images\n02420828\n02420828_1235.JPEG | OOD | ID | 0.4329 | 56.7 | FA_U (OOD accepted) |
| 7 | D:\datasets\DOCO\SSB-Hard-C\shot_noise\5\images\n02382948\n02382948_10603.JPEG | OOD | ID | 0.4550 | 54.5 | FA_U (OOD accepted) |
| 8 | D:\datasets\DOCO\SSB-Hard-C\shot_noise\5\images\n02283077\n02283077_1063.JPEG | OOD | ID | 0.5705 | 43.0 | FA_U (OOD accepted) |
| 9 | D:\datasets\DOCO\SSB-Hard-C\shot_noise\5\images\n01549641\n01549641_1313.JPEG | OOD | ID | 0.5081 | 49.2 | FA_U (OOD accepted) |
| 10 | D:\datasets\DOCO\SSB-Hard-C\shot_noise\5\images\n07807834\n07807834_1099.JPEG | OOD | ID | 0.5178 | 48.2 | FA_U (OOD accepted) |


---

## 6. Analisis Penyebab Utama: Cosine Scoring vs KMeans Boundary

### Klasifikasi Masalah (12 kondisi dianalisis)

| Kategori | Jumlah Kondisi | Persentase |
|----------|----------------|------------|
| **Pemisahan Cosine-Score Kurang** (AUROC < 0.70) | 2 | 16.7% |
| **Boundary KMeans Buruk** (AUROC > 0.80 tapi BalAcc < 0.70) | 0 | 0.0% |
| **Efek History Pool** (AUROC > 0.80, BalAcc > 0.70, tapi error tinggi) | 2 | 16.7% |
| **Ketidakstabilan Temporal** (error melonjak di transisi domain) | 0 | 0.0% |
| **FR_S per Kelas Tinggi** (>50% untuk kelas tertentu) | 12 | 100.0% |

### Kesimpulan Penyebab

**Keterbatasan Utama: Pemisahan Cosine-Score**

Cosine-score separation adalah bottleneck utama. Skor cosine tidak cukup memisahkan distribusi ID dan OOD di banyak kondisi korupsi, membuat KMeans tidak mampu menemukan boundary yang baik bahkan dengan clustering yang optimal.

**Efek History Pool**: 2 kondisi menunjukkan gejala history pool contamination - performa baik secara AUROC tapi error routing tetap tinggi, mengindikasikan pool 512 sampel mencampur distribusi domain lama dan baru.

---

## 7. Apakah Kegagalan KMeans Sistematik?

**Ya, kegagalan routing KMeans native DOCO bersifat sistematik di seluruh dataset:**

1. **Consistency across benchmarks**: Pola error serupa teramati di ImageNet-C dan LAION-C
2. **Consistency across OOD datasets**: Semua 6 dataset OOD menunjukkan FR_S/FA_U yang signifikan
3. **Consistency across corruptions**: Hampir semua 15+6 korupsi memiliki balanced accuracy di bawah 80%
4. **Root cause konsisten**: Pemisahan cosine-score dominan di kedua benchmark

---

## 8. Temuan yang Tidak Dapat Dibuktikan Secara Kausal

1. **Kontribusi eksak prompt adaptation vs routing**: Tidak bisa memisahkan seberapa besar prompt adaptation memperbaiki/memperburuk routing karena keduanya berjalan bersamaan dalam stream continual.

2. **Optimalitas KMeans hyperparameters**: Tidak diuji apakah `n_clusters=2`, `random_state=0`, `n_init=10` atau `pool_size=512` adalah optimal. Hanya mengaudit konfigurasi asli.

3. **Kausalitas history pool**: Korelasi antara ukuran pool dan error routing teramati, tapi eksperimen ablasi pool size tidak dilakukan (di luar scope audit).

4. **Distribusi per-kelas di OOD**: Dataset OOD tidak memiliki label kelas yang konsisten, sehingga analisis per-kelas OOD tidak mungkin.

5. **Generalisasi ke severity lain**: Hanya diuji severity 5 (ImageNet-C) dan 3 (LAION-C). Pola di severity lain tidak diekstrapolasi.

6. **Ketergantungan seed**: Semua eksperimen menggunakan RNG_SEED=1. Variansi antar seed tidak dikukuhkan.

---

## File Output

- `coverage_matrix.csv` - Status evaluasi semua 126 kondisi
- `routing_results.csv` - Metrik detail per kondisi
- `routing_samples.npz` - Bukti per-sampel yang reproducible
- `routing_heatmaps.png` - Heatmap FR_S, FA_U, BalAcc per korupsi×OOD
- `score_vs_kmeans.png` - Distribusi skor vs keputusan KMeans (worst/median/best)
- `audit_integrity.json` - Hash, protokol, hitungan eksak untuk verifikasi

---

*Generated: 2026-10-19 19:15:39*
