# CK2 granularity sweep: number of class groups k (descriptive follow-up to PILOT_CK2_ID.md)

Frozen 2026-12-02, committed before any number of this sweep was computed. CPU only, RTX 3060 stored logits, IN-C sev 5,
6 OOD streams x 15 domains x seeds 1-3, unknown ratio 0.50. Exactly the data, K2, features, fusion and units of
PILOT_CK2_ID.md Q2. Labels used ON PURPOSE (oracle residual statistics). The class-conditional line is already closed
(NO-GO, 2026-11-25); this sweep is descriptive and cannot reopen it. Code:
`research_integration/strong_method/diag/ck2_k_sweep.py`.

## Question
PILOT_CK2_ID.md fixed k = 16 class groups a priori. Does any granularity between the global residual (k = 1) and the
per-class residual (k = 1000) beat the global residual or global K2?

## Arms
O-group(k) for k in {2, 4, 8, 16, 32, 64, 128, 256}: k-means (seed 0, 20 inits) on the L2-normalised rows of the ViT
head W (model weights only), residual mean per group over the knowns, correction applied by predicted class, empty group
-> global residual D (as PILOT_CK2_ID). Endpoints: O-global (k = 1) and O-class (k = 1000), plus base (global K2, no
correction). Configs TK and T as PILOT_CK2_ID.

## Gate
k = 16, O-global, O-class and base must reproduce logs/pilot_ck2_id.md Q2 to 2 decimals (T H: base 77.90, O-global 77.71,
O-group16 77.77, O-class 76.72; TK H: 74.78 / 74.45 / 74.51 / 72.02). Mismatch -> stop, report, no sweep numbers.

## Report (descriptive, no decision)
Per k and config: ACC, AUROC, H (90 units, seed mean); dH vs base and vs O-global with wins / 90 and Wilcoxon p; mean
number of knowns per non-empty group per domain. Figure: dH vs k (log scale), T and TK, for H and AUROC.
Pre-stated reading: "an intermediate k helps" only if some k has dH vs base > 0 with >= 60 / 90 wins on T.
