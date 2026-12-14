# X9: efisiensi bersih (1 thread BLAS / OpenMP / MKL untuk semua konfigurasi; amandemen A20-eff)

Temuan jalur kode ditulis sebelum pengukuran: `X9_CODEPATH.md`.

## A3 ulang (protokol PART 11 A3: Textures domain 01, batch 0 warm-up, 3 ulangan Latin square, proses baru per run)

| sistem | peak allocated GiB | peak reserved GiB | GPU compute s (b1-155) | ms/img GPU | wall harness s/domain (1 thread) | wall harness s/domain A3 lama (24 thread) | ACC |
|---|---|---|---|---|---|---|---|
| DOCO+P1 | 3.687 ± 0.000 | 4.570 ± 0.000 | 58.1 ± 0.0 | 5.86 | **75.3 ± 3.3** | 109.3 ± 28.0 | 0.6274 |
| PACE ViT-only (PO_LR+K2) | 3.688 ± 0.000 | 4.531 ± 0.000 | 59.1 ± 0.0 | 5.96 | **74.5 ± 0.6** | 410.7 ± 36.6 | 0.6362 |
| DOCO+DINOv2 | 4.840 ± 0.000 | 5.574 ± 0.000 | 125.4 ± 0.2 | 12.64 | **156.8 ± 1.5** | 197.3 ± 13.0 | 0.6274 |
| PACE full | 4.840 ± 0.000 | 5.922 ± 0.000 | 126.4 ± 0.1 | 12.74 | **156.3 ± 1.1** | 188.9 ± 6.2 | 0.6362 |

A4: pertumbuhan memory_allocated b1→b155 maksimum 0.00 MiB (ambang 64).
ACC per konfigurasi sama di ketiga ulangan (lihat cost_online_blas1.csv).

## Format PART 18 (NVML peak per proses, s/domain 01, rel. Tent pada benchmark yang sama; 1 thread)

| baris | benchmark | s/domain 1 thread | rel. Tent 1 thread | s/domain PART 18 (24 thread) | rel. Tent PART 18 | NVML peak MiB 1 thread | NVML peak MiB PART 18 | status |
|---|---|---|---|---|---|---|---|---|
| tent | imagenet_c | 37.8 ± 0.1 | 1.00 | 36.1 | 1.00 | 6218 | 6218 | 3/3 OK |
| DOCO+P1 | imagenet_c | 73.5 ± 0.4 | 1.94 | 114.6 | 3.17 | 5080 | 5080 | 3/3 OK |
| PACE w/o DINOv2 | imagenet_c | 74.1 ± 0.2 | 1.96 | 441.6 | 12.24 | 5040 | 5040 | 3/3 OK |
| DOCO+DINOv2 | imagenet_c | 154.7 ± 0.7 | 4.09 | 209.3 | 5.80 | 6108 | 6108 | 3/3 OK |
| PACE | imagenet_c | 156.2 ± 0.9 | 4.13 | 205.1 | 5.68 | 6464 | 6464 | 3/3 OK |
| tent | laion_c | 37.8 ± 0.1 | 1.00 | 35.4 | 1.00 | 6218 | 6218 | 3/3 OK |
| DOCO+P1 | laion_c | 77.7 ± 0.2 | 2.06 | 116.8 | 3.30 | 5142 | 5142 | 3/3 OK |
| PACE w/o DINOv2 | laion_c | 78.7 ± 0.6 | 2.08 | 420.9 | 11.90 | 5030 | 5030 | 3/3 OK |
| DOCO+DINOv2 | laion_c | 163.8 ± 1.8 | 4.33 | 225.7 | 6.38 | 6282 | 6282 | 3/3 OK |
| PACE | laion_c | 164.0 ± 0.2 | 4.34 | 204.7 | 5.78 | 5980 | 5980 | 3/3 OK |

Baris TRIADE (COMPOSED) tidak diukur ulang dan tidak boleh masuk tabel paper sebagai pengukuran. Tabel lama tetap disimpan.

## Temuan

- Prediksi X9_CODEPATH (a)-(c) terpenuhi: dengan 1 thread, PACE ViT-only = 74,5 ± 0,6 s vs DOCO+P1 75,3 ± 3,3 s (A3);
  dalam format PART 18 1,96× vs 1,94× Tent (IN-C) dan 2,08× vs 2,06× (LAION). Selisih biaya K2 < 1 s per domain
  (9.984 gambar). PACE penuh tidak memburuk (156,3 s vs 188,9 s lama) dan sama dengan DOCO+DINOv2 (156,8 s).
  Waktu GPU dan memori puncak identik dengan A3 lama (allocated 3,687/3,688/4,840/4,840 GiB).
- Jadi angka 12,24× / 11,90× Tent untuk "PACE w/o DINOv2" di TABLE_EFFICIENCY_5080.md adalah artefak rebutan thread
  OpenBLAS (24 pthread spin) dengan KMeans/decode di thread utama, bukan biaya metode. Angka untuk paper: tabel ini.
- Seluruh konfigurasi menjadi lebih cepat dengan 1 thread (DOCO+P1 1,63× → ~1,0× DOCO native tidak diukur ulang;
  DOCO native, baseline lain selain Tent tidak diukur ulang, jadi kolom "rel. DOCO" lama tidak dipakai).
- Catatan proses: satu tes CPU ringan (1 thread, nice 19, 70 s) berjalan bersamaan dengan run A3 rep 1 VIT_K2
  (13:27); run itu 75,2 s vs 74,1 / 74,1 s pada rep 2–3, jadi pengaruhnya ≤ 1 s.
- GPU-jam aktual X9: 13:25–14:47 ≈ 1,4 jam.
