# Tabel 3: closed-set ImageNet-C (5080, seed 1-3, ACC %, 15 domain)

| Arm | ACC | +K2 | ΔK2 |
|---|---|---|---|
| A0 | 65.00 ± 0.18 | 65.13 ± 0.15 | +0.13 |
| A0_ALL | 63.99 ± 0.83 | 64.09 ± 0.83 | +0.10 |
| PO_LR | 65.58 ± 0.27 | 65.73 ± 0.27 | +0.15 |
| PO_LR_ALL | 64.60 ± 0.27 | 64.69 ± 0.28 | +0.09 |

PO_LR+K2 − A0: +0.73 pp, domain naik 11/15

PO_LR+K2 − PO_LR: +0.15 pp, domain naik 13/15

A0+K2 − A0: +0.13 pp, domain naik 14/15

Parity: A0 mean ACC per seed [64.93, 65.2, 64.86] (CLOSED_REPORT: 65.00 mean over seeds)
