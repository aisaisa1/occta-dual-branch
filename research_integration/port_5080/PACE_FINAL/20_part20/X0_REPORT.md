# X0: audit artefak dan gate (CPU) — commit kode 3996b45, PREREG ec37dc1

## Inventaris (`X0_INVENTORY.json`)

| benchmark | domain × stream × seed | A0 | PO_LR | PO_LR_ALL | DINOv2 | label + batch_idx |
|---|---|---|---|---|---|---|
| IN-C sev 5 | 270 | 270 | 270 | 270 | 270 | 270 |
| LAION-C int 3 | 108 | 108 | 108 | 108 | 108 | 108 |
| LAION-C int 1 (SM15 stage 2) | 108 | 36 (seed 1 = cache P1) | 108 | 108 | 108 | 108 |

A0 LAION-C int 1 seed 2–3 tidak pernah dijalankan (SM15 stage 2 hanya arm PO_LR*). Tidak ada eksperimen PART 20 yang
membutuhkannya (X7/X8 memakai PO_LR dan DINOv2). Tidak ada GPU dijalankan untuk melengkapinya.

## Gate

| gate | hasil | status |
|---|---|---|
| G-parity-K2 | M2 dan M5 per domain vs `01_main`: max \|ΔH\| = 0,0 atas 756/756 sel | PASS |
| G-parity-pop | P1, P2, P6, P7 vs `_posthoc` E4 per domain: max \|Δ\| = 0,0 (1.512 sel ACC/AUROC/H); vs `population_ablation.csv`: 2,8e-14 | PASS |
| G-parity-mode | mean/std vs E11 C1/C2 per domain: 0,0 (756 sel); vs `calibration_alternatives.csv`: 4,3e-14 | PASS |
| G-int1 | PACE LAION-C int 1 replay 73,057 / 86,750 / 79,018 vs SM15 73,06 / 86,75 / 79,02 (108 domain) | PASS |

Semua eksperimen yang bergantung pada `part20_k2x` boleh berjalan.
