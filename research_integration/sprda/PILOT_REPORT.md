# SPRDA dev pilot (CPU replay, 3060 PO_LR outputs, seeds 1–3; PROTOCOL_SPRDA_PILOT.md)

## places365

| Arm | ACC | AUROC (pre) | H | ΔH vs B0 (per seed) | AUROC post | ‖f_d‖/‖f_0‖ known / unknown | cos(f_d,f_0) known / unknown | cos(Δ, Δ_ALL) |
|---|---|---|---|---|---|---|---|---|
| B0 | 66.81 | 82.53 | 73.73 | +0.00 (+0.00, +0.00, +0.00) | 82.53 | 1.000 / 1.000 | 1.0000 / 1.0000 | +0.000 |
| B1 | 66.81 | 83.47 | 74.11 | +0.38 (+0.47, +0.33, +0.35) | 83.48 | 0.996 / 0.988 | 0.9966 / 0.9935 | +0.047 |
| B2 | 66.81 | 83.50 | 74.12 | +0.39 (+0.48, +0.34, +0.37) | 83.51 | 0.996 / 0.988 | 0.9971 / 0.9940 | +0.048 |
| B3 | 66.81 | 83.51 | 74.12 | +0.40 (+0.48, +0.35, +0.37) | 83.52 | 0.996 / 0.988 | 0.9970 / 0.9936 | +0.048 |
| B3P | 66.81 | 83.50 | 74.12 | +0.39 (+0.48, +0.33, +0.37) | 83.50 | 0.996 / 0.988 | 0.9971 / 0.9940 | +0.048 |

Referensi AUROC: R1 (re-alignment closed-form per batch dari f_0) 81.66 · K2(cabang ALL, 2× compute) 86.52

## ssb_hard

| Arm | ACC | AUROC (pre) | H | ΔH vs B0 (per seed) | AUROC post | ‖f_d‖/‖f_0‖ known / unknown | cos(f_d,f_0) known / unknown | cos(Δ, Δ_ALL) |
|---|---|---|---|---|---|---|---|---|
| B0 | 66.68 | 68.62 | 67.60 | +0.00 (+0.00, +0.00, +0.00) | 68.62 | 1.000 / 1.000 | 1.0000 / 1.0000 | +0.000 |
| B1 | 66.68 | 68.99 | 67.78 | +0.17 (+0.25, -0.20, +0.47) | 68.99 | 0.995 / 0.991 | 0.9955 / 0.9932 | +0.022 |
| B2 | 66.68 | 68.98 | 67.77 | +0.17 (+0.22, -0.18, +0.46) | 68.98 | 0.995 / 0.991 | 0.9961 / 0.9943 | +0.023 |
| B3 | 66.68 | 68.97 | 67.77 | +0.17 (+0.18, -0.18, +0.50) | 68.97 | 0.995 / 0.991 | 0.9960 / 0.9939 | +0.023 |
| B3P | 66.68 | 69.11 | 67.83 | +0.23 (+0.25, -0.14, +0.59) | 69.11 | 0.995 / 0.991 | 0.9962 / 0.9942 | +0.023 |

Referensi AUROC: R1 (re-alignment closed-form per batch dari f_0) 67.15 · K2(cabang ALL, 2× compute) 67.43

## Waktu (CPU, ms per batch, skor + update)

B0 0.86 · B1 3.26 · B2 3.80 · B3 4.10 · B3P 4.11  · DOCO per batch (3060 GPU) 1712 ms

## Keputusan pra-registrasi

Arm terbaik B1–B3 di Places: B3 {"G1": false, "G2": true, "G3": true, "G4": true} · B3: {"G1": false, "G2": true, "G3": true, "G4": true} · G5 (mekanisme B3): False

**NO-GO**
