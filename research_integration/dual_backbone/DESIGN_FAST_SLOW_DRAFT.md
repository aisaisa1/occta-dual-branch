# Fast-slow design for VRDD + frozen DINOv2 (2026-11-21; analysis and protocol only, no GPU)

Inspiration check: FusionNet-FR (PeerJ CS, doi 10.7717/peerj-cs.3620) is a DualNet-style fast/slow **time-series forecasting**
model; only the fast/slow principle (DualNet, Pham et al. 2021, complementary learning systems) is borrowed, not its design.

## 1. Diagnosis (all numbers: 5080 seed 1, dev = Places365 + SSB-Hard, mean of 15 domains)
| Hypothesis | Direct evidence | Verdict |
|---|---|---|
| H1 semantic representation not discriminative enough | DINO neighbour true-class purity 16.4% at 1000 classes (E5); both-wrong 24.6% (DB1_E3_DIAG) | supported for kNN-type use of DINO features; NOT tested for class-prototype use |
| H2 corruption information disturbs the representation | source-bank kNN OOD 73.35 < energy 76.53 (E4); target-memory graph worse (E5) | consistent, never tested directly (no moment correction tried) |
| H3 routing rejects informative knowns | 36.8% of knowns rejected, ACC 38.4 vs 82.7; but oracle admission +0.63 (U1), recall +12.5 pp -> +0.12 (SM10); XD_REJ pool fails all grid points (audit R) | rejected knowns matter, **admitting them does not**; they are near misses: true-class median rank 1.2-1.4, top-5 70-71% (branch), 77% (fused) |
| H4 E3 transfer reduces complementarity | error phi 0.512 -> 0.516, disagreement 39.6 -> 39.0; 2/3 of the net gain on samples DINO already solves | supported (absorption) |
| H5 update direction does not generalise | 25.4% of E3 CE targets are unknown samples; XD10 < XD05; per-domain correlation weak | suggestive only; no gradients stored |

Unknown: whether DINO features carry class information that its own linear head does not use; whether corruption is mostly a
shared moment shift in DINO space; whether intermediate VRDD features are more complementary than logits (not cached).

Synthesis: the reachable error mass is **near-miss knowns whose true class is already in the fast learner's top-5**. Every failed
attempt used the slow branch either as a second 1000-way voter (LOGP, E3: redundant) or as a 1000-class neighbourhood (E4, E5:
impure). Neither restricts the slow branch to the decision the fast branch is actually unsure about.

## 2. Candidates
### K1 CN-TSR: corruption-normalised slow verification of fast candidates (post-hoc, no parameter update)
- Problem: near-miss knowns (H3) and corruption-shifted slow features (H2).
- Flow: x -> VRDD (fast, adapting) -> LOGP with DINO head -> candidate set C_k (top-5) ; x -> DINO CLS f -> moment correction
  f' -> cosine to source prototypes restricted to C_k -> re-rank; class-conditional source evidence -> OOD score.
- Equations: m_t <- a m_t + (1-a) mean{f_i : z_i > 0} (per dim, also v_t); f' = l2((f - m_t)/sqrt(v_t) * sqrt(v_s) + m_s)
  (WHT) or l2(f - m_t + m_s) (CEN); mu_c = l2(mean of source bank features of class c);
  y_hat = argmax_{c in C_k} [ LOGP_c + beta log softmax_{c in C_k}(cos(f', mu_c)/tau) ];
  s_ood = ZRUN( E_fast, E_DINO, max_{c in C_k} cos(f', mu_c) ).
- New information vs LOGP/E3: head-independent source class geometry (labelled source, allowed), corruption moments
  separated from per-sample semantics, and the fast learner's candidate set as a restriction (5-way instead of 1000-way).
- Updated parameters: none (only running moments). Inference: one extra 1024x1000 matmul per batch (negligible; DINO
  forward already paid).
- Risks: confirmation bias none (no update); collapse none; unknown contamination of m_t (gate z > 0 still admits about 26%
  unknowns, so moments are biased on SSB-Hard); prototypes from 10 images/class are thin.
- Expected: ACC up only if NCM-in-C_k beats LOGP-in-C_k on near misses; AUROC via CC uncertain.
- Novelty: moderate. T3A (prototype head adjustment) and AdaNPC (source kNN memory, ICML 2023) are closed-set and use the
  adapting model's own features; CDIM fuses logits. Distinct here: fast proposes / slow verifies within the candidate set,
  open-set-gated moment correction of a frozen foundation branch, class-conditional source evidence for detection.
  It is method-agnostic (also applies to DOCO): reported as a module, with attribution on DOCO + DINO.
### K2 SSA: slow-structure anchor for the fast update
- Problem: E3 transfers label decisions (absorption, H4). Replace DOCO's L_reg anchor ||S(prompted) - S(raw ViT)||_F by
  ||S(prompted) - S(f')||_F on admitted samples, S = cosine similarity matrix: the fast learner inherits the slow branch's
  relational geometry (corruption-normalised), not its argmax.
- Parameters: VRDD prompts (as DOCO). GPU run needed. Risk: E5 purity 16% says raw DINO structure is poor; K2 is only
  sensible if K1's normalisation raises class geometry (NCM CEN/WHT >> RAW). Novelty moderate-high (anchor substitution in
  an OCTTA regulariser); literature check needed (relational KD exists outside TTA).
### K3 SGU: slow-gated admission of the fast update
- Use K1's class-conditional evidence to admit samples into the native loss. Evidence against: oracle admission ceiling
  +0.63 (U1), SM10 +0.12. Kept only as a documented rejected option.

## 3. Choice: K1 (falsifiable now on CPU from cached E4 features; directly targets the measured near-miss structure; its
## components decide whether K2 is worth a GPU run). Pseudocode:
```
init m_t, v_t = None; protos mu_c from the source bank; (m_s, v_s) from the bank
for each batch x (stream order, domains carried over):
    lp_f = log_softmax(VRDD(x)); lp_d = log_softmax(DINO_head(x)); lf = (lp_f + lp_d) / 2
    z = runz(E_fast_det) + runz(E_dino)                        # D1 detector
    update (m_t, v_t) with DINO_CLS(x)[z > 0]                  # no labels
    f' = l2(WHT/CEN(DINO_CLS(x)));  C = top5(lf)
    y = argmax_{c in C} lf_c + beta * log_softmax_C(cos(f', mu_c) / tau)
    s_ood = runz(E_fast_det) + runz(E_dino) + runz(max_{c in C} cos(f', mu_c))
    VRDD adapts natively (unchanged)
```

## 4. Minimum validation: stage E6 (CPU, db1_e6_tsr.py; Amendment D4)
Questions answered by one run: DINO features carry unused class information (NCM vs DINO head; TSR vs LOGP inside the same
top-5); corruption separable as moments (CEN/WHT vs RAW); slow branch repairs rejected / both-wrong knowns (rej, bw columns,
oracle-in-top-5 ceiling); detection value of class-conditional evidence (CC, ZRUN_E_CC) and whether E4's failure was
corruption shift (SKNN on normalised features). Not answerable without GPU: intermediate VRDD features; feature-based update
(K2) vs native and E3.

## 5. Decision rule and outlook
GO/NO-GO in Amendment D4. If NO-GO: the dual-backbone line stops (E3C is withdrawn, it had no new hypothesis beyond
contamination). Q1 outlook today: VRDD-1x (+1.2 ImageNet-C, +2.4 LAION-C, no extra compute) plus a well-controlled negative
study of frozen-foundation fusion is a solid thesis contribution; it is not yet a Q1-level method gain. K1 passing D4 would
be the first fair gain over DOCO + DINO.
