# SM-4 protocol: VRDD (variance-reduced DOCO with a decoupled detection path), frozen 2026-11-17 before any SM-4 outcome

## Method (fixed a priori; no further selection on Places)
- Classification paths: K = 3 native DOCO+P1 trajectories that differ only in the stream-start prompt initialisation seed.
- Detection path: one DOCO+P1 trajectory whose update admits every image of the batch (`A0_ALL`); routing still runs.
- Output per image: y_hat = argmax_c (1/K) sum_k softmax(f(x; p_k))_c ; score s(x) = logsumexp_c f(x; p_det)_c (energy, ID-high).
- Paths never exchange information. Cost: (K+1) x DOCO adaptation and inference.

Motivation (Places DEV evidence, one seed each):
- DOCO's constant-norm sign walk makes single trajectories high-variance: seed 1 vs 2 differ by 0.74 ACC and 0.47 H.
- K=2 seed ensemble equals the K=2 heterogeneous ensemble (A0+s2 ACC 66.68; A0+PO 66.67), so the effect is variance reduction, not objective diversity.
- Admitting unknowns into the update raises separability (KR-ALL AUROC +3.0); energy on that path gives AUROC 84.49 at the cost of no ACC, because it is not used for prediction.

## Evaluation
- Method seed j in {1,2,3}: classification seeds {3j-2, 3j-1, 3j}; detection seed j.
- Places (DEV): all 3 method seeds. Other 5 OOD streams (held-out for the method): method seed 1 first, then seeds 2-3 if GPU time allows.
- Baseline: DOCO+P1, seeds 1..3 (entropy score, official), plus DOCO+P1 with energy score as the score-choice control.
- Ablations (Places, method seed 1): K in {1,2,3}; detection path removed (score = energy of the classification ensemble); entropy vs energy score; detection path only (K=1, A0 + A0_ALL score).
- Report ACC, AUROC, H per domain and macro; paired differences per method seed vs the matching baseline seed; compute cost.
- Claim rule: improvement claimed only if the mean over method seeds exceeds the baseline mean by more than the combined seed std, and in >= 4/6 streams.
