# X9 langkah 1: jalur kode K2 di `online/pace_online.py` (ditulis sebelum pengukuran X9)

Commit dasar: `ec37dc1` (PREREG + A20-eff). Belum ada angka X9 yang diukur saat file ini ditulis. Angka lama yang
sudah terlihat: `13_online/cost_online.csv` (A3, 24 thread BLAS) dan diagnosa satu run `OPENBLAS_NUM_THREADS=1`
(PACE ViT-only 118,0 s wall).

## Perbandingan jalur K2

| aspek | PACE ViT-only (`--cost VIT_K2`) | PACE penuh (`--cost PACE`) |
|---|---|---|
| konfigurasi | `COST_CFG["VIT_K2"] = ("PO_LR", k2=True, dino=False)` | `COST_CFG["PACE"] = ("PO_LR", k2=True, dino=True)` |
| fitur | hook `vit.head` → `features_for` (GPU, torch fp32) → `.cpu().numpy().astype(float64)` | sama persis |
| K2 | `k2_on_features(st["k2n"], f64)`: numpy float64 di CPU, mean/std per batch, `(x−μ)/σ·σ_S+μ_S`, lalu `@ FK.W.T` (64×768 · 768×1000) | sama persis (fungsi dan state yang sama) |
| device / dtype | CPU, float64, numpy → OpenBLAS | sama |
| urutan operasi dalam `after_forward` | features_for → K2 → selesai | features_for → K2 → DINOv2 forward (GPU, `.cpu()` sinkron) → lse/logsm/RunningZ (numpy, bukan BLAS 3) |
| antara batch | kembali ke harness: KMeans (sklearn, OpenMP), lalu decode 64 gambar (PIL, satu thread utama) | kembali ke harness; decode kedua 64 gambar untuk DINOv2 di `load_dino_batch` (fase data loading) |

`both_modes=False` di mode cost, jadi jalur ON-R (`K2.__call__` atas logit fp16) **tidak** dijalankan di kedua
konfigurasi. Kode K2 identik; perbedaannya hanya **apa yang terjadi di CPU segera setelah matmul K2**.

## Pool thread di proses (threadpoolctl, env vrdd5080, Intel Core Ultra 9 285K, 24 core, tanpa HT)

- numpy: OpenBLAS 0.3.18 `pthreads`, **24 thread**, `architecture: Prescott` (CPU 285K tidak dikenali OpenBLAS 0.3.18
  sehingga memakai kernel generik lama; matmul float64 lebih lambat dari semestinya).
- torch: libgomp (OpenMP) 24 thread, MKL 24 thread; sklearn KMeans memakai OpenMP yang sama.
- scipy: OpenBLAS 0.3.17 terpisah, 24 thread.

## Penjelasan (hipotesis, diuji oleh pengukuran X9)

1. Setelah sebuah panggilan BLAS paralel selesai, thread pekerja OpenBLAS (pthreads) melakukan busy-wait (spin)
   beberapa saat sebelum tidur. Thread OpenMP (libgomp) juga spin (`GOMP_SPINCOUNT`). Dengan 24 + 24 thread pada 24
   core, terjadi oversubscription.
2. Pada **PACE ViT-only**, tepat setelah matmul K2 harness kembali ke pekerjaan CPU: KMeans (OpenMP 24 thread) dan
   decode gambar satu thread untuk batch berikutnya. Keduanya berebut core dengan thread OpenBLAS yang masih spin,
   jadi wall time naik (410,7 s) sementara waktu GPU tidak berubah (67,9 s vs 65,7 s DOCO+P1).
3. Pada **PACE penuh**, setelah matmul K2 thread utama langsung masuk ke forward DINOv2 di GPU dan menunggu
   `.cpu()` sinkron (~0,4 s per batch). Selama jeda GPU itu thread OpenBLAS selesai spin dan tidur sebelum KMeans dan
   decode berikutnya mulai. Jadi kodenya sama, tetapi jeda GPU setelah K2 menyerap fase spin; rebutan tidak muncul
   (188,9 s, sejalan dengan DOCO+DINOv2 197,3 s).
4. Prediksi yang bisa diuji: dengan `OPENBLAS_NUM_THREADS=OMP_NUM_THREADS=MKL_NUM_THREADS=1` untuk semua konfigurasi,
   (a) wall PACE ViT-only turun mendekati DOCO+P1 (selisih ≈ biaya K2 satu thread), (b) PACE penuh dan DOCO+DINOv2
   tidak memburuk berarti, (c) waktu GPU dan memori puncak tidak berubah untuk semua konfigurasi. Kalau (a) tidak
   terjadi, hipotesis ini salah dan dilaporkan begitu.

Catatan: KMeans pada pool 1-D (≤ 512 skor) dengan OpenMP 1 thread tidak mengubah hasil (A11 closure: jumlah thread tidak
mengubah trajectory; `ONLINE_CHECK.md` baris 42–48). ACC per konfigurasi tetap dicek di setiap run.
