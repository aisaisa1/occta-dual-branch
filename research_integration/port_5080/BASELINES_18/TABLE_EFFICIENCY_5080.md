# PART 18 (A18): efficiency table, RTX 5080 (DOCO-table format)

Workload: Textures, seed 1, domain 01 (IN-C shot_noise / LAION-C vertical_lines), domain 00 = warm-up (natives) or stored boundary (ours). Fresh process per measurement, GPU idle before each start, 3 repeats (Latin-square order), mean ± sd. Memory = peak per-process NVML (nvidia-smi -lms 50), MB = MiB. Time (rel.) = s per domain 01 / Tent on the same benchmark. ACC / AUROC / H: comparators seed 1 over all 6 streams (native score; energy in extra columns); ours seed 1 (main) and the 3-seed mean copied from TABLES_PART2_5080 (last columns). Native rows: logit dump ON (no switch in the wrapper; same for all). Our rows: P1 preprocessing is part of the method.

| Method | Update | Enc. | Memory MB IN-C | Memory MB LAION | Time rel. Tent IN-C | Time rel. Tent LAION | ACC IN-C | ACC LAION | AUROC IN-C | AUROC LAION | H IN-C | H LAION | s/domain IN-C | s/domain LAION | rel. DOCO IN-C | rel. DOCO LAION | torch reserved MB IN-C | torch reserved MB LAION | AUROC energy IN-C | AUROC energy LAION | H energy IN-C | H energy LAION | ours 3-seed ACC/AUROC/H IN-C | ours 3-seed ACC/AUROC/H LAION |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Source | – | 1 | 1386 ± 0 | 1386 ± 0 | 0.49 | 0.51 | 51.36 | 6.76 | 70.38 | 52.90 | 58.34 | 11.00 | 17.8 | 18.2 | 0.25 | 0.26 | 1020 | 1020 | 68.06 | 53.92 | 57.33 | 11.05 | – | – |
| Tent | Norm | 1 | 6218 ± 0 | 6218 ± 0 | 1.00 | 1.00 | 26.24 | 0.13 | 52.79 | 50.13 | 28.22 | 0.26 | 36.1 | 35.4 | 0.51 | 0.51 | 5818 | 5818 | 50.54 | 49.28 | 27.36 | 0.26 | – | – |
| EATA | Norm | 1 | 10864 ± 0 | 11020 ± 0 | 1.03 | 1.05 | 49.04 | 17.04 | 65.85 | 54.59 | 52.82 | 22.80 | 37.3 | 37.2 | 0.53 | 0.54 | 10464 | 10620 | 63.70 | 54.19 | 51.92 | 22.67 | – | – |
| E-COME | Norm | 1 | 6156 ± 0 | 10776 ± 0 | 1.04 | 0.62 | 54.78 | 4.65 | 73.66 | 51.62 | 60.82 | 7.73 | 37.6 | 21.8 | 0.54 | 0.32 | 5756 | 10376 | 73.07 | 52.11 | 60.53 | 7.74 | – | – |
| SAR | Norm | 1 | 6220 ± 0 | 6220 ± 0 | 1.95 | 1.97 | 52.48 | 2.30 | 64.70 | 50.54 | 56.86 | 4.13 | 70.5 | 69.8 | 1.00 | 1.01 | 5820 | 5820 | 62.70 | 50.58 | 55.93 | 4.13 | – | – |
| S-COME | Norm | 1 | 6220 ± 0 | 6220 ± 0 | 1.93 | 1.96 | 41.58 | 0.10 | 65.07 | 50.40 | 45.96 | 0.19 | 69.6 | 69.4 | 0.99 | 1.01 | 5820 | 5820 | 64.00 | 50.30 | 45.45 | 0.19 | – | – |
| OSTTA | Norm | 1 | 11090 ± 0 | 11090 ± 0 | 1.43 | 1.45 | 57.08 | 8.33 | 69.78 | 49.43 | 62.22 | 12.11 | 51.7 | 51.2 | 0.74 | 0.74 | 10690 | 10690 | 66.94 | 48.78 | 61.00 | 11.99 | – | – |
| UniEnt | Norm | 1 | 11814 ± 0 | 11814 ± 0 | 1.46 | 1.51 | 60.20 | 18.90 | 76.70 | 59.46 | 66.85 | 26.36 | 52.7 | 53.4 | 0.75 | 0.78 | 11414 | 11414 | 77.88 | 60.17 | 67.24 | 26.42 | – | – |
| STAMP | Norm | 1 | 8322 ± 0 | 9644 ± 0 | 9.25 | 9.47 | 51.56 | 9.48 | 72.74 | 52.86 | 58.25 | 14.20 | 334.0 | 335.0 | 4.76 | 4.87 | 7922 | 9244 | 71.63 | 51.67 | 57.86 | 14.08 | – | – |
| DPCore | Prompts | 1 | 9654 ± 0 | 9500 ± 0 | 2.13 | 2.18 | 55.83 | 18.76 | 76.43 | 59.03 | 64.07 | 26.64 | 76.7 | 77.1 | 1.09 | 1.12 | 9246 | 9092 | 78.16 | 60.23 | 64.65 | 26.78 | – | – |
| CoTTA | All | 1 | OOM (plain) / 4948 GC | OOM (plain) / 4948 GC | 3.31 | 3.48 | 51.22 | 5.77 | 68.18 | 51.22 | 57.57 | 9.44 | 119.6 | 123.3 | 1.70 | 1.79 | 4540 | 4540 | 64.49 | 52.54 | 55.98 | 9.51 | – | – |
| ViDA | Adapters | 1 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| DOCO | Prompts | 1 | 5462 ± 0 | 4826 ± 0 | 1.95 | 1.95 | 63.85 | 20.83 | 81.75 | 58.33 | 71.29 | 28.94 | 70.2 | 68.8 | 1.00 | 1.00 | 5062 | 4426 | 83.07 | 60.64 | 71.78 | 29.25 | – | – |
| DOCO+P1 | Prompts | 1 | 5080 ± 0 | 5142 ± 0 | 3.17 | 3.30 | 64.95 | 22.51 | 83.60 | 61.63 | 72.71 | 31.41 | 114.6 | 116.8 | 1.63 | 1.70 | 4680 | 4742 | = main | = main | = main | = main | 65.02 / 83.53 / 72.73 | 22.08 / 60.37 / 30.66 |
| PACE w/o DINOv2 | Prompts | 1 | 5040 ± 0 | 5030 ± 0 | 12.24 | 11.90 | 66.27 | 24.44 | 85.22 | 64.09 | 74.21 | 33.17 | 441.6 | 420.9 | 6.29 | 6.11 | 4640 | 4630 | = main | = main | = main | = main | 66.32 / 85.11 / 74.20 | 24.63 / 63.99 / 33.36 |
| DOCO+DINOv2 | Prompts | 2 | 6108 ± 0 | 6282 ± 0 | 5.80 | 6.38 | 70.29 | 26.22 | 85.66 | 62.91 | 76.89 | 33.74 | 209.3 | 225.7 | 2.98 | 3.28 | 5708 | 5882 | = main | = main | = main | = main | 70.28 / 85.55 / 76.84 | 26.05 / 61.96 / 33.32 |
| PACE | Prompts | 2 | 6464 ± 0 | 5980 ± 0 | 5.68 | 5.78 | 70.75 | 27.21 | 86.58 | 64.17 | 77.57 | 34.84 | 205.1 | 204.7 | 2.92 | 2.97 | 6064 | 5580 | = main | = main | = main | = main | 70.79 / 86.54 / 77.57 | 27.40 / 64.14 / 35.03 |
| TRIADE+DINOv2+K2 | Prompts (x2) | 3 | 6772 [14454] | 6772 [14444] | 26.55 | 28.21 | 70.75 | 27.21 | 86.76 | 66.71 | 77.61 | 35.15 | 958.3 | 998.3 | 13.65 | 14.50 | 6372 | 6372 | = main | = main | = main | = main | 70.79 / 86.78 / 77.64 | 27.40 / 66.19 / 35.22 |
| DINOv2-L alone (frozen) | – | 1 | 2642 ± 0 | 2642 ± 0 | 2.85 | 4.20 | – | – | – | – | – | – | 102.8 | 148.8 | 1.46 | 2.16 | 2276 | 2276 | – | – | – | – | – | – |

Notes:
- CoTTA: plain: OOM at 16 GB; numbers with gradient checkpointing (GC)
- ViDA: BLOCKED (ViDA checkpoint missing)
- DOCO+P1: P1 is part of the method
- PACE w/o DINOv2: P1 is part of the method; wall time includes CPU thread contention of the K2 float64 numpy step without DINOv2 (GPU compute ~70 s/domain, same as DOCO+P1; diagnostic OPENBLAS_NUM_THREADS=1 gives ~118 s, PACE_FINAL/13_online/ONLINE_CHECK.md:146); protocol unchanged, perlu keputusan
- DOCO+DINOv2: P1 is part of the method
- PACE: P1 is part of the method
- TRIADE+DINOv2+K2: COMPOSED, not measured: time = sum of PACE w/o DINOv2 + PO_LR_ALL+K2 + DINOv2 alone; memory = sequential max (parallel sum in brackets); wall time includes CPU thread contention of the K2 float64 numpy step without DINOv2 (GPU compute ~70 s/domain, same as DOCO+P1; diagnostic OPENBLAS_NUM_THREADS=1 gives ~118 s, PACE_FINAL/13_online/ONLINE_CHECK.md:146); protocol unchanged, perlu keputusan
- DINOv2-L alone (frozen): breakdown component

Successful repeats per (row, bench): {"source|imagenet_c": 3, "tent|imagenet_c": 3, "eata|imagenet_c": 3, "eatacome|imagenet_c": 3, "sar|imagenet_c": 3, "sarcome|imagenet_c": 3, "ostta|imagenet_c": 3, "eataunient|imagenet_c": 3, "stamp|imagenet_c": 3, "dpcore|imagenet_c": 3, "cotta|imagenet_c": 0, "doco|imagenet_c": 3, "cotta (GC)|imagenet_c": 3, "DOCO+P1|imagenet_c": 3, "PACE w/o DINOv2|imagenet_c": 3, "DOCO+DINOv2|imagenet_c": 3, "PACE|imagenet_c": 3, "TRIADE branch PO_LR_ALL+K2|imagenet_c": 3, "DINOv2-L alone|imagenet_c": 3, "source|laion_c": 3, "tent|laion_c": 3, "eata|laion_c": 3, "eatacome|laion_c": 3, "sar|laion_c": 3, "sarcome|laion_c": 3, "ostta|laion_c": 3, "eataunient|laion_c": 3, "stamp|laion_c": 3, "dpcore|laion_c": 3, "cotta|laion_c": 0, "doco|laion_c": 3, "cotta (GC)|laion_c": 3, "DOCO+P1|laion_c": 3, "PACE w/o DINOv2|laion_c": 3, "DOCO+DINOv2|laion_c": 3, "PACE|laion_c": 3, "TRIADE branch PO_LR_ALL+K2|laion_c": 3, "DINOv2-L alone|laion_c": 3}

## Two-encoder breakdown (same workload)

| Bench | DINOv2-L alone s | DINOv2-L alone MB | PACE − PACE w/o DINOv2 s | MB | DOCO+DINOv2 − DOCO+P1 s | MB |
|---|---|---|---|---|---|---|
| IN-C | 102.8 | 2642 | -236.5 | +1424.0 | +94.7 | +1028.0 |
| LAION-C | 148.8 | 2642 | -216.3 | +950.0 | +108.8 | +1140.0 |

## Paired (descriptive, seed 1, per-domain units, cluster bootstrap over the 6 streams, B 10000)

| Bench | Comparison | Metric | mean Δ | CI95 | wins |
|---|---|---|---|---|---|
| IN-C | PACE − DOCO (strongest) | ACC | +6.91 | [+6.55, +7.22] | 90/90 |
| IN-C | PACE − DOCO (strongest) | AUROC | +4.82 | [+3.67, +5.80] | 87/90 |
| IN-C | PACE − DOCO (strongest) | H | +6.27 | [+6.10, +6.47] | 90/90 |
| IN-C | PACE w/o DINOv2 − DOCO (strongest) | ACC | +2.42 | [+2.16, +2.67] | 80/90 |
| IN-C | PACE w/o DINOv2 − DOCO (strongest) | AUROC | +3.46 | [+2.50, +4.50] | 89/90 |
| IN-C | PACE w/o DINOv2 − DOCO (strongest) | H | +2.92 | [+2.66, +3.20] | 88/90 |
| IN-C | TRIADE+DINOv2+K2 − DOCO (strongest) | ACC | +6.91 | [+6.55, +7.22] | 90/90 |
| IN-C | TRIADE+DINOv2+K2 − DOCO (strongest) | AUROC | +5.01 | [+3.75, +6.31] | 85/90 |
| IN-C | TRIADE+DINOv2+K2 − DOCO (strongest) | H | +6.32 | [+5.80, +6.77] | 90/90 |
| IN-C | PACE − DOCO (strongest) | ACC | +6.91 | [+6.55, +7.22] | 90/90 |
| IN-C | PACE − DOCO (strongest) | AUROC | +4.82 | [+3.67, +5.80] | 87/90 |
| IN-C | PACE − DOCO (strongest) | H | +6.27 | [+6.10, +6.47] | 90/90 |
| LAION-C | PACE − DOCO (strongest) | ACC | +6.39 | [+4.45, +8.19] | 21/36 |
| LAION-C | PACE − DOCO (strongest) | AUROC | +5.83 | [+3.80, +8.38] | 28/36 |
| LAION-C | PACE − DOCO (strongest) | H | +5.90 | [+3.59, +8.21] | 21/36 |
| LAION-C | PACE w/o DINOv2 − DOCO (strongest) | ACC | +3.61 | [+1.86, +5.56] | 25/36 |
| LAION-C | PACE w/o DINOv2 − DOCO (strongest) | AUROC | +5.76 | [+2.75, +8.60] | 27/36 |
| LAION-C | PACE w/o DINOv2 − DOCO (strongest) | H | +4.22 | [+1.85, +6.85] | 25/36 |
| LAION-C | TRIADE+DINOv2+K2 − DOCO (strongest) | ACC | +6.39 | [+4.45, +8.19] | 21/36 |
| LAION-C | TRIADE+DINOv2+K2 − DOCO (strongest) | AUROC | +8.38 | [+4.38, +13.28] | 30/36 |
| LAION-C | TRIADE+DINOv2+K2 − DOCO (strongest) | H | +6.21 | [+3.64, +8.78] | 22/36 |
| LAION-C | PACE − DOCO (strongest) | ACC | +6.39 | [+4.45, +8.19] | 21/36 |
| LAION-C | PACE − DOCO (strongest) | AUROC | +5.83 | [+3.80, +8.38] | 28/36 |
| LAION-C | PACE − DOCO (strongest) | H | +5.90 | [+3.59, +8.21] | 21/36 |

Note: our systems are evaluated on the P1 sample lists and the natives on the native loader's samples (same domains and streams); the pairing is by (stream, domain), descriptive only.
