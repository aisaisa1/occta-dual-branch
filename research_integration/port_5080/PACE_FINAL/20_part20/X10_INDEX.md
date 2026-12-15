# X10: indeks output paper PART 20

Dibuat oleh `pace_final/part20_x10.py`. Tabel yang sudah ada tidak dihitung ulang; berkas di bawah adalah sumbernya.

## Tabel

| X10 | isi | berkas | status |
|---|---|---|---|
| T5 diperluas | P0–P7 dengan CI, near/far, IN-C + LAION-C int 3 | `20_part20/X10_T5_population.md` (+ `.csv`) | baru |
| T5 held-out | P0–P7 LAION-C int 1 | `23_laion_i1_population/TABLE_X7.md` | X7 |
| T-mekanisme | X1 (komposisi λ), X2 (P1 − P2 per mode), X3 (regresi) | `20_part20/X1_TABLE.md`, `X2_TABLE.md`, `X3_TABLE.md` | X1-X3 |
| T-baseline-P1 | baseline native, +P1, +P1+K2 vs PACE | `21_baselines_p1/TABLE_BASELINES_P1.md` | X5 |
| T-efisiensi | 1 thread BLAS, A3 + format PART 18 | `25_efficiency_rerun/TABLE_X9.md` | X9 |
| T-ratio 3 seed | r 0,10-0,90, 6 sistem, kontras | `22_ratio_seeds/TABLE_RATIO_SEEDS.md` | X6 |
| T-held-out | LAION-C int 1 | `23_laion_i1_population/TABLE_X7.md` | X7 |
| T-post-hoc | S-E, S-MSP, S-ML, S-ET, S-RZ, S-BC, S-K2 | `29_posthoc_controls/TABLE_X15.md`; ringkas di `20_part20/MANUSCRIPT_DATA.md` (a) | X15 |
| T-pesaing OSTTA | LU-OSTTA | **belum ada**: kode belum rilis; keputusan `amendment_A20_x12` (tunggu sampai 5 Jan 2027) | X12 menunggu |
| T-encoder-setara baseline | M, M+DINO, M+K2, M+K2+DINO | `27_baseline_dino/TABLE_X13.md` (seed 1; IN-C seed 2-3 BLOCKED) | X13 |
| tambahan | K2 pada DINOv2 (X14), sensitivitas (X16), FC vs diag (X8), closed-set R3 | `28_k2_second_backbone/TABLE_X14.md`, `30_k2_sensitivity/TABLE_X16.md`, `24_fc_analysis/TABLE_X8.md`, `20_part20/CLOSED_R3.md` | – |
| Holm | 7 uji konfirmatori | `20_part20/HOLM.md` | – |

## Figur

| X10 | berkas |
|---|---|
| F20_1 komposisi λ | `20_part20/F20_1_lambda.pdf/png` |
| F20_3 dalam stream | `20_part20/F20_3_within_stream.pdf/png` |
| F20_4 energi | `20_part20/F20_4_energy.pdf/png` |
| ratio 3 seed (satu-satunya figur naskah) | `22_ratio_seeds/fig_ratio_3seeds.pdf/png` |
| FC vs diag | `20_part20/F20_5_fc_vs_diag.pdf/png` (baru) |

Klaim yang boleh dan tidak boleh ditulis: `20_part20/CLAIMS_LEDGER.md`. Ringkasan: `20_part20/SUMMARY.md`.
