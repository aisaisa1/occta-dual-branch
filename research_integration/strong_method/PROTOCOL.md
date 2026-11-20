# SM-1 protocol: update-capacity screening on Places365 (DEV), frozen 2026-11-16 before any SM GPU outcome

## Why this experiment (diagnosis, CPU, existing outputs; see RESEARCH_LOG.md §D)
- Every admission/selection lever tested so far is capped near +1 pp H on Places:
  oracle best-of-arm per domain (A0/ADD/ADD_RAND/ADD_K/ALL/DROP) = 73.22 (+1.06); oracle-CE update on blur +1.4 (UB-E2);
  ADD-K oracle +0.12. Selection alone cannot reach the +4 pp targets.
- Post-hoc levers on cached A0 features (exact pinv(W) reconstruction) move ACC by at most +0.7 (T3A, with AUROC -4.8);
  closed-form moment correction gives ACC +0.1, AUROC +0.9..+1.1.
- The update itself is structurally weak [MATH, update_mechanism_audit]: DOCO re-creates AdamW every batch, so each
  refine is a constant-norm sign step (||dp|| = 7.84 regardless of residual or gradient agreement; sign agreement only
  0.66 at n=31, MN-SNR); and only the final-layer CLS moments are aligned, using 300 source samples.
- Never tested: (i) carrying optimizer state across batches, (ii) multi-layer moment alignment.

## Arms (run_sm.py; doco.py not edited; same samples, order, seed, routing code, lr, betas, wd, EMA, beta)
| Arm | Change vs native DOCO+P1 | Hypothesis |
|---|---|---|
| A0 | none (bitwise P1 parity every batch, boundary parity) | reference |
| PO | refine AdamW state (step, m, v) persists across batches/domains | H-PO: averaging gradients over batches turns the residual-blind sign walk into an SNR-weighted step; ACC and AUROC up |
| ML | L_stat = mean over 12 per-layer CLS of (||sigma-sigma_s|| + ||mu-mu_s||); layer 12 = DOCO train_info; layers 1..11 from src_stats_ml.pt (1,865 ImageNet-train images, DOCO's entropy filter, seed 20261116) | H-ML: final-layer moments under-constrain 6,144 prompt dims; intermediate alignment (FOA, Niu et al. ICML 2024) restores corrupted early representations; ACC up |
| PO_ML | both | additivity |
Bootstrap (stream batch 0, 50 steps) is native in every arm (gate: batch-0 logits/mask bitwise P1).

## Metrics and decision (per arm vs A0 = cached P1, 15 domains, one seed)
- ACC (knowns), AUROC (negative entropy, ID positive), H = 2AU/(A+U); FA_U, FR_S; macro over domains.
- Screening pass: dH >= +0.55 (tau, frozen earlier) and dACC >= -0.55 and >= 10/15 domains with dH > 0.
- Research target recorded, not a gate: +4 pp each on ACC, AUROC, H.
- Single seed and single stream = screening only. A claim needs 3 seeds and the 5 other OOD streams.
- No hyperparameter of PO/ML is tuned in SM-1; any later change is an amendment with a date.
