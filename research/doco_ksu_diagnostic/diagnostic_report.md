# DOCO K/S/U Diagnostic

Run label: **DIAGNOSTIC**, not full reproduction.

Native DOCO path: `DOCO.forward` performed routing, KMeans ID/OOD splitting, and prompt adaptation for predicted ID samples.
Source statistics used 8 entropy-filtered ImageNet train samples and adaptation used 1 step; paper/default benchmark settings are therefore not reproduced.

Cohorts: K=200, S=200, U=200.
Metrics: AUROC S/U=0.652425, FR_S=0.670000, FA_U=0.195000, FPR95 S/U=0.805000.
Diagnostic invariance: predictions_equal=True, model_state_equal=True.

Available compensation evidence is batch-level `compensation_applied`, `loss_raw`, `loss_new`, and `loss_adapt`; no per-sample compensated feature/logit or delta score is exposed by native DOCO.
