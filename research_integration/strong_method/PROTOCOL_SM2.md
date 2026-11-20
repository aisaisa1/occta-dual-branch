# SM-2 protocol: decoupled detection path and source-statistic control (frozen 2026-11-16, before any SM-2 GPU outcome)

## C3 decoupled detection (DD), formal definition
Two independent DOCO states on the same stream, same backbone, same seed:
- classification path c: update U with native admission; output prediction y_hat = argmax f(x; p_c).
- detection path d: update U' with all-image admission (arm U'_ALL); OOD score s(x) = -H(softmax f(x; p_d)).
The paths never exchange information, so DD(c, d) is computed exactly by combining the saved outputs of two arms
(diag/d4_decoupled.py). Metrics: ACC from y_hat, AUROC from s, H from both. Cost: 2x adaptation compute.

Evidence before SM-2 (exact, CPU): DD(A0, KR-ALL) = ACC 65.95, AUROC 82.92, H 73.36 (+1.20 vs A0, which is 72.16).

## Arms (run_sm2.py; run_sm.py arms are unchanged)
| Arm | Purpose |
|---|---|
| A0_ALL, domains 0-1 only | harness check: must reproduce KR-ALL outputs (same seed, deterministic) |
| SS | control for ML: final-layer-only alignment, with the 1,865-image layer-12 source stats instead of DOCO's 300-image stats |
| U*_ALL | detection path for the best SM-1 update U* (if U* ≠ A0) |

## Decision
- DD(U*, U*_ALL) vs A0: report dACC, dAUROC, dH with per-domain counts. Pass: same as SM-1 (dH >= 0.55, dACC >= -0.55, >= 10/15 domains).
- SS vs ML: if SS ≥ ML − 0.2 pp H, the ML gain is attributed to better source statistics, not to multi-layer alignment.
- No tuning. One seed (screening).
