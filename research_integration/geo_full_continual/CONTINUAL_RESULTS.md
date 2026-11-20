# GEO-FC results: GEO_K (self-state K) vs DOCO + P1, full continual, Places365-C, 15 domains (closed loop)

**Stream:** one stream, seed 1, 149,760 samples. **Engineering:** all preflight checks and per-batch gates PASS (`PREFLIGHT_REPORT.md`). Each GEO batch is gated for: own-count K, routing computed once, FIFO appended once, used = top-K(support).

## 1. Complete stream (official aggregation = mean over 15 domains, pp)

| | ACC | AUROC | **H** | FA_U | FR_S | admitted / domain | purity |
|---|---|---|---|---|---|---|---|
| A0 native (P1) | 65.95 | 79.92 | **72.16** | 29.72 | 33.51 | 4,803 | 69.03 |
| GEO (self-state K) | 65.55 | 81.62 | **72.59** | 33.37 | 33.24 | 4,999 | 66.65 |
| **Δ GEO − A0** | **−0.40** | **+1.69** | **+0.43** | **+3.65** | −0.27 | +196 | −2.38 |

**Pooled over all 149,760 samples** (a different aggregation, reported for completeness):
- A0: H 72.09 (ACC 65.95, AUROC 79.48);
- GEO: H 72.53 (ACC 65.55, AUROC 81.18);
- Δ H = +0.45.

## 2. Per domain (Δ GEO − A0, pp)

| # | Domain | ΔACC | ΔAUROC | **ΔH** | FA_U A0 → GEO | purity: A0 / GEO-own native / GEO used |
|---|---|---|---|---|---|---|
| 0 | gaussian_noise | −0.04 | +1.05 | +0.42 | 25.9 → 28.0 | 70.2 / 69.6 / 68.6 |
| 1 | shot_noise (DEV) | +0.50 | +3.16 | **+1.62** | 27.4 → 30.3 | 69.5 / 69.1 / 67.8 |
| 2 | impulse_noise | +0.68 | +2.44 | +1.40 | 28.4 → 30.5 | 69.5 / 69.4 / 67.9 |
| 3 | defocus_blur (DEV) | −0.10 | +3.05 | +0.99 | 28.7 → 27.4 | 66.9 / 68.4 / 70.9 |
| 4 | glass_blur (DEV) | −0.56 | +2.54 | +0.46 | 31.4 → 34.2 | 65.2 / 66.0 / 63.6 |
| 5 | motion_blur (VAL) | −1.08 | +1.71 | −0.09 | 29.9 → 30.2 | 66.6 / 67.9 / 68.1 |
| 6 | zoom_blur (VAL) | −0.98 | +0.60 | −0.43 | 31.4 → 36.8 | 66.5 / 66.9 / 61.6 |
| 7 | snow | −0.46 | +1.27 | +0.24 | 31.8 → 32.7 | 68.3 / 69.3 / 68.3 |
| 8 | frost (VAL) | 0.00 | +2.02 | +0.85 | 29.5 → 35.9 | 70.2 / 69.7 / 65.7 |
| 9 | fog | +0.02 | +2.27 | +1.00 | 28.9 → 36.0 | 71.1 / 70.0 / 66.2 |
| 10 | brightness | −0.22 | +1.73 | +0.68 | 30.0 → 32.8 | 72.4 / 71.9 / 71.6 |
| 11 | contrast | **−2.24** | +1.03 | **−0.96** | 28.5 → **44.6** | 70.8 / 69.2 / **56.8** |
| 12 | elastic_transform | +0.24 | +0.81 | +0.46 | 32.2 → 33.9 | 67.4 / 68.0 / 66.3 |
| 13 | pixelate | −1.06 | +0.69 | −0.32 | 30.3 → 33.3 | 70.6 / 70.1 / 68.2 |
| 14 | jpeg_compression | −0.62 | +1.03 | +0.08 | 31.5 → 34.1 | 70.1 / 70.1 / 68.1 |

**Sign counts:**
- ΔH > 0 in **11/15** domains; ΔAUROC > 0 in **15/15**; ΔACC > 0 in 4/15 (one is exactly 0).
- FA_U is higher for GEO in 14/15 domains.

**Subsets (descriptive only, not selected):**
- **DEV** {shot, defocus, glass}: ΔH +1.02, ΔAUROC +2.92, ΔACC −0.05. This is consistent with E0021's 20-step DEV result (+1.36).
- **VAL** {gaussian, motion, zoom, frost}: ΔH +0.19, ΔAUROC +1.35, ΔACC −0.53. This sits between E0028 (−0.49, 20-step) and DEV.

## 3. Runtime and memory
- **GEO:** 3,942 s for 15 domains. **A0 (P1):** 3,971 s. There is no measurable overhead, because the support reuses DOCO's own raw-CLS forward and adds a 64 × 20k matmul per batch.
- **Peak reserved VRAM:** 7.1 GiB for GEO (the 20k × 768 bank is held on the GPU) against 5.3–5.4 GiB for A0.
