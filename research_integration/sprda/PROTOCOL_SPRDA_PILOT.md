# PROTOCOL SPRDA-PILOT — Semantic-Preserving Residual Detection Adaptation (FROZEN 2026-11-23, before any SPRDA number)

Scope: falsification pilot of one detection-branch candidate on top of F+K2 (ViT-B/16, DOCO + PO_LR, 3060 outputs).
No DINO. No held-out stream (Textures, iNaturalist, SUN, NINCO, LAION-C) is read. No hyperparameter sweep.

## 1. Why CPU replay is exact
The adapter acts only on the CLS feature after the FILTERED branch and never feeds back into the prompts, the DOCO routing,
or the PO_LR optimizer. The classification trajectory is therefore identical to the recorded PO_LR run, and a continual
replay over the recorded per-sample features (in stream order, batch by batch) is the online algorithm. Only deviation:
features are recovered from fp16-stored logits (exact pinv(W); max logit reconstruction error 1.4e-3, d29).

## 2. Mechanism and formulas
```
x_t ─► ViT-B + p_c (PO_LR, unchanged) ─► f_c (CLS) ─► K2 ─► f_0 ──► head W,b ─► class prediction  (= F+K2, unchanged)
                                                         │
                                                         └► adapter A_θ (rank 16, residual) ─► f_d ─► head W,b ─► LSE ─► unknown score
                                                                ▲ updated with batch t (no labels), after scoring batch t
```
Notation: batch B_t (64 samples), f_c,i recovered CLS, (μ_s, σ_s) = DOCO train_info (source CLS mean/std, 768-d),
C_t ⊂ B_t = DOCO routing mask of the PO_LR run (label-free admission, "FILTERED candidates").

K2 (unchanged, d30/d31):  m_t = 0.9 m_{t-1} + 0.1 mean_B(f_c), s_t = 0.9 s_{t-1} + 0.1 std_B(f_c)
                          f_0 = (f_c − m_t) ⊘ s_t ⊙ σ_s + μ_s
Adapter:                  f_d = f_0 + W_up GELU(W_down sg(f_0)),  W_down ∈ R^{16×768} ~ N(0, 1/768), W_up ∈ R^{768×16} = 0
Score:                    s_i = LSE(W f_d,i + b)   (frozen head);  prediction uses f_0 only.
Order (pre/post): batch t is scored with θ_{t−1}; then ONE Adam step (lr 1e-3, betas 0.9/0.999, no wd) on batch t;
                  Adam state persists across batches and domains of a stream (reset per stream and seed). Post-update
                  scores are logged as a diagnostic only.
Losses (all on f_d of batch t, no labels):
  B1  L_mom = ‖std_B(f_d) − σ_s‖₂ + ‖mean_B(f_d) − μ_s‖₂                              (DOCO-style, ALL samples)
  B2  L = L_mom + λ · mean_{i∈C_t} (1 − cos(f_d,i, sg f_0,i)),  λ = 1                  (semantic preservation on candidates)
  B3  L = L_mom^w + λ · (same preservation term)
      L_mom^w = sqrt(Σ_j w_j (std_B(f_d)_j − σ_s,j)²) + sqrt(Σ_j w_j (mean_B(f_d)_j − μ_s,j)²)
      residual after K2 (batch t, before the update): r_t,j = |mean_B(f_0)_j − μ_s,j| / σ_s,j + |log(std_B(f_0)_j / σ_s,j)|
      causal EMA: ρ_t = 0.9 ρ_{t−1} + 0.1 r_t (ρ_0 = r_1);  w_t = ρ_t / mean_j(ρ_t)   (mean weight 1 ⇒ not a global loss scale)
  B3P control: identical to B3 but w_t permuted by one fixed random permutation of the 768 dims (seed 0): same weight
      distribution and loss scale, no alignment with the residual. B2 is the uniform-weight control (w ≡ 1).
B0 = F+K2: f_d = f_0.

## 3. Data and units
Places365-C dev and SSB-Hard dev (ImageNet-C sev 5, 15 domains, κ = 0.5), seeds 1–3 (3060 runs main/seed2/seed3, PO_LR).
Per domain: ACC (of F+K2; identical for all arms by construction), AUROC of s, H. Mean over domains per seed, then seeds.

## 4. Pre-registered decision (per stream mean over 3 seeds)
GO iff all hold for the best of B1/B2/B3 (and, for the mechanism claim, for B3 specifically):
  G1 Places365: H(arm) − H(B0) ≥ +1.0 pp;  G2 ACC(arm) − ACC(B0) ≥ −0.2 (holds by construction; verified);
  G3 SSB-Hard: H(arm) − H(B0) ≥ −0.2;      G4 overhead: adapter time per batch ≤ 10% of the measured DOCO per-batch time
     (3060: 267 s / 156 batches) — far below VRDD's +110%;
  G5 mechanism: H(B3) − max(H(B1), H(B2), H(B3P)) ≥ +0.2 on Places365 and ≥ 0 on SSB-Hard.
Verdict: GO (G1–G5) | GO-without-mechanism (G1–G4 but not G5: a working adapter, no evidence for residual weighting) |
NO-GO (G1 or G3 fails) | INCONCLUSIVE (seed sign disagreement on G1 or G5: fewer than 3/3 seeds with the stated sign).
Reported regardless: per-domain H, norm ratio ‖f_d‖/‖f_0‖ and cos(f_d, f_0) for knowns/unknowns, cosine between the
adapter correction Δ = f_d − f_0 and the ALL-branch correction K2(f_ALL) − f_0, AUROC of a closed-form per-batch
re-alignment of f_0 (R1, "is the adapter only redoing moment alignment?"), K2-of-ALL AUROC (reference ceiling), runtime.
Fixed constants (no sweep): rank 16, lr 1e-3, λ 1, EMA 0.9, one step per batch.
