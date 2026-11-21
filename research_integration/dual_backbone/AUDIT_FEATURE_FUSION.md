# Dual-backbone strategy revision: feature-level complementarity audit (2026-11-21; design and feasibility only, no GPU)

E6 (CN-TSR) is stopped per D4 and is not reopened. This audit separates three claims that were mixed before:
**system-level improvement** (VRDD + DINO vs DOCO), **attribution / fairness** (vs DOCO + DINO, compute), and
**algorithmic novelty** (a mechanism beyond adding a stronger backbone).

## 1. Number reconciliation (never mix rows from different blocks)
| Block | Benchmark / streams | Seeds / hardware | Score | DOCO | Ours |
|---|---|---|---|---|---|
| A. DOCO paper Table 1 | ImageNet-C sev 5, kappa 0.5, 6 OOD streams, ViT-B | as published | energy AUROC | ACC 61.5, AUROC 82.7, H 70.1 | - |
| B. Our reproduction (DOCO_PROTOCOL_AUDIT.md) | same, 6 streams | seed 1, 3060 | entropy -> energy | A0 (native preprocessing) 64.04; P1 (fixed preprocessing) 65.57 | - |
| C. VRDD table (VRDD1X_TABLE_3060.txt) | same, 6 streams | seeds 1-3, 3060 | energy | DOCO+P1 65.26 / 83.55 / 72.89 | VRDD-1x 66.44 / 83.49 / 73.61; VRDD-2x AUROC 86.10, H 74.57 |
| D. Dual-backbone dev (E1) | **2 dev streams only** (Places365, SSB-Hard) | seed 1, 5080 | D1 detector ZRUN | DOCO 65.40; DOCO+DINO 70.47 / H 73.40 | VRDD+DINO 70.63 / H 73.76 |
Notes: our DOCO reproduction is about 2.5-4 ACC above the paper (cause not identified; the paired comparisons use our
reproduced DOCO only). "VRDD about 68" does not correspond to any single-model row: the closest are Places365 seed-1
ensembles (K=3, 3x compute) at 67.35-67.67; VRDD-1x is 66.44 on 6 streams x 3 seeds. Block D is dev-only and must not be
put next to blocks A-C.
Reading of D: **system level** +5.2 ACC over DOCO is real; **attribution**: DOCO + DINO gets +5.1 with the same rule, so
almost all of it comes from the second backbone; **compute**: DINOv2-L/14 at 224 px is about 4.6x the FLOPs of ViT-B/16 (params x tokens)
(304M vs 86M parameters, 256 vs 196 tokens), so the system costs about 5.6x DOCO (with VRDD-1x) or about 6.6x (with VRDD-2x).

## 2. Architectures compared
| Design | What is shared | Compute vs DOCO | Strength | Weakness | Novelty |
|---|---|---|---|---|---|
| VRDD (shared backbone, decoupled paths) | one ViT-B, prompts; classification path PO_LR and optional detection path PO_LR_ALL | 1x (VRDD-1x) or 2x | ACC +1.18 (6 streams x 3 seeds), +2.42 LAION-C at 1x; 2x path +2.5 AUROC | gains modest | optimizer memory + task decoupling in OCTTA: moderate |
| Two-head multi-task (one backbone, separate cls / OOD heads) | backbone and prompts; heads separate | about 1x | cheapest decoupling | not built; the detection head needs a training signal without labels | low-moderate (multi-head OSR exists) |
| Heterogeneous dual backbone (adapting ViT-B + frozen DINOv2-L) | nothing (two models) | about 5.6x | +5 ACC system-level | fully shared by DOCO + DINO; post-hoc (E1, A/B, E4, E5, E6) and CE distillation (E3) gave at most +0.4 over DOCO + DINO | low as fusion (CDIM, static fusion widely used); only a mechanism that makes the adaptive branch more complementary would be new |

## 3. Unused information in features (audit)
- The DINOv2 `_lc` head (local dinov2 hub code, classifiers.py, layers = 4) already reads the CLS tokens of the **last 4
  blocks plus the mean patch token** of the last block (5 x 1024 = 5120 d). E6 used only the final CLS (1 of 5 parts),
  which partly explains NCM 57.5% < head 62.2%.
- Still unused by any head: (a) spatial patch structure (not averaged), (b) DINO blocks earlier than the last 4,
  (c) ViT-B features jointly with DINO features (each head sees only its own backbone).
- Linear algebra caveat: a linear probe on [f_ViT ; f_DINO] equals a sum of two linear heads trained **jointly**, i.e.
  logit-additive fusion with jointly fitted weights. Its gain over LOGP can come only from joint fitting (complementary
  directions, re-weighting) or from more source training data, not from feature interactions. A non-linear probe (one
  hidden layer) is needed to test interactions. Both need a "retrained single probes + LOGP" control on the same data.
- Both-wrong samples (24.6% of dev knowns): in E6 the truth was in the fused top-5 for 59%, so class evidence exists in
  the logits but is mis-ranked; whether pooled features rank it better is exactly the untested question.

## 4. Experiment design: stage F (feature complementarity), dev only
New hypothesis H_F (different from E6: parametric, jointly trained, multi-block, both backbones; not prototype re-ranking):
"a source-trained joint readout over ViT-B and DINOv2-L features recovers class evidence that independently trained heads
and logit fusion miss."
**F1 (cheap diagnostic, frozen backbones only).** Features: ViT-B/16 augreg2 (P1 transform, source model, no prompts)
final-norm CLS (768 d); DINOv2-L/14 `_lc` input (5120 d). Source data: ImageNet **train**, 60 images per class (first files
per class in sorted order, disjoint from the D2 bank's first 10): 50 for training, 10 for selecting weight decay. Dev: the
Places365 and SSB-Hard P1 sample lists (labels only for evaluation). Probes (trained on source labels only, CPU):
  P0 original heads + LOGP (reference A); P1 retrained ViT probe, P2 retrained DINO probe, LOGP(P1, P2) (reference B);
  P3 linear probe on the concatenation; P4 one-hidden-layer MLP (1024 units) on the concatenation.
Controls: single-backbone probes (P1, P2), concatenation (P3), interaction (P4). DOCO + DINO and VRDD + DINO are F2.
**F2 (only if F1 is GO; needs harness copies that save pre-head CLS of the adapting model).** Replace the frozen ViT-B
features by the adapting model's features from DOCO (A0) and VRDD (PO_LR) runs; apply the F1 probes unchanged;
compare VRDD + DINO vs DOCO + DINO (attribution) and vs LOGP (E1).
**F1 GO/NO-GO (fixed now):** GO if max(P3, P4) >= max(A, B) + 1.0 dev ACC (mean of 2 streams x 15 domains), positive on
both streams, no dev domain below -1.0, and on both-wrong samples (w.r.t. A) rescued minus harmed > 0. Otherwise NO-GO:
feature-level fusion of frozen pooled representations adds nothing beyond logit fusion; the heterogeneous dual-backbone
line is then closed as an algorithmic route (the system-level result stays reportable with its attribution).
Detection is not part of F1 (ACC only); AUROC enters only in F2.
Cost: GPU extraction about 1.5 h on the 5080 (60k source images x 2 backbones about 15 min; 30 dev domains: DINOv2-L
about 2 min per domain as in E4, ViT-B about 0.5 min); storage about 4.3 GB fp16; probe training on CPU in minutes.
F2: about 2 h (DOCO and VRDD reruns with feature capture, 2 streams). No test stream is touched.

## 5. Novelty review (web-checked 2026-11-21)
- ViDA (Liu et al., ICLR 2024): high-/low-rank adapters with per-sample homeostatic fusion inside one backbone, closed-set
  CTTA; fusion of adapter branches, not of backbones.
- CDIM (arXiv 2611.04489, NeurIPS 2026): frozen DINO + CLIP, gated information maximisation, closed-set online TTA.
- Static multi-backbone feature fusion is common: concatenation of a domain model and DINOv2 for retrieval (Frontiers in
  Medicine 2025), horizontal fusion across IN21k / DINOv2 / CLIP backbones about +0.5 (arXiv 2607.10391), frozen CLIP +
  DINOv3 with an MLP for deepfake detection (CVPRW 2026). None of these is open-set continual TTA.
- Assessment: a source-trained cross-backbone readout is not novel by itself. A defensible contribution needs F2 to show
  an effect specific to the adaptive branch (e.g. VRDD features becoming more complementary than DOCO's), otherwise the
  result is a system-level engineering gain.

## 6. Decision requested
F1 is the single next diagnostic. It needs approval for about 1.5 h of 5080 GPU feature extraction (no download: ImageNet
train is already on the 5080). Scripts will be written and frozen with this rule before any run.

## Amendment F1-A (2026-11-21, before any F1 script or run; supersedes the F1 rule in section 4)
1. **Scope.** F1 tests a *frozen* ViT-B (source model, no prompts) with a *frozen* DINOv2-L. A NO-GO closes only the
   frozen static readout. It does **not** refute adaptive feature fusion (F2) or the interactive architecture of
   DESIGN_INTERACTIVE_DB.md; the earlier sentence "the heterogeneous dual-backbone line is then closed" is withdrawn.
2. **Probes** (all trained on source labels only): P0 original heads + LOGP (reference A); P1 / P2 linear ViT / DINO,
   LOGP(P1, P2) (B_lin); P5 / P6 MLP ViT / DINO, LOGP(P5, P6) (B_mlp); P3 linear on the concatenation; P4 MLP on the
   concatenation. P4, P5 and P6 get the identical training and tuning budget.
3. **Data.** ImageNet train, classes in sorted order, files in sorted order per class: files[0:10] = D2 bank (unused),
   files[10:60] = probe train (50 / class, 50,000), files[60:70] = probe validation (10 / class, 10,000). Disjointness is
   asserted on full paths; ImageNet val (source of the test ID images) is never read. Limitation: the original heads
   were trained on the full 1.28 M images (ViT-B augreg2 fine-tuned on IN-1k; DINOv2 `_lc` head on IN-1k), the probes on
   about 4%. Retrained probes can therefore be weaker than the original heads; this is why the GO rule compares with
   max(A, B_lin, B_mlp, best single-backbone probe).
4. **Inputs and preprocessing.** ViT-B: pinned augreg2 checkpoint (sha 32aa17d6...), CLS after the final norm
   (`forward_head(pre_logits=True)`, 768 d); dev images through the P1 transform (CenterCrop 224 + Normalize 0.5); source
   images through Resize(256) + CenterCrop(224) + Normalize 0.5 (ImageNet-C images were made by resize 256 / crop 224,
   so this matches their geometry). DINOv2-L: the `_lc` head input (CLS of the last 4 blocks + mean patch of the last
   block, 5120 d), transform as in E4/DB0 (Resize 256, CenterCrop 224, ImageNet mean/std). Parity gates during
   extraction: ViT head(CLS) equals the model logits (max |d| <= 1e-3); DINO linear_head(input) equals the model logits and
   matches the DB0 cache on dev (max |d| <= 0.05, as E4). Dev samples = the P1 sample lists (as E4).
5. **Fixed configuration (before any dev number exists).** Per-dimension standardisation with mean / std of the probe
   train split only (never target statistics). Linear: one layer. MLP: Linear(d, 1024) - GELU - Dropout(0.2) -
   Linear(1024, 1000). Optimiser AdamW, lr 1e-3, cosine schedule, 20 epochs, batch 1024, seed 0, label smoothing 0.
   Weight decay grid {1e-4, 1e-3, 1e-2} per probe, selected by **source-validation ACC only**; the dev set is evaluated
   once with the selected configuration (the full grid on dev is never computed).
6. **Measurements.** Dev ACC (knowns) per stream and per domain; both-wrong cell defined by the original heads (A):
   rescued (wrong under A, right under the probe) and harmed (right under A, wrong under the probe); change of the
   true-class rank and of top-5 accuracy vs A; per-domain dACC.
7. **Decision vs interpretation.** Method-development GO (proceed to F2): max(P3, P4) >= max(A, B_lin, B_mlp, P1, P2, P5,
   P6) + 1.0 dev ACC, positive on both streams, no dev domain below -1.0, both-wrong rescued > harmed. Interpretation only
   (never a gate): P4 - P3 = value of non-linear interaction; P3 - B_lin = value of joint fitting; P5 / P6 - P1 / P2 =
   value of head capacity; P4 - max(P5, P6) = cross-backbone value at equal capacity.
8. Target labels are used only for evaluation. Test streams are not touched.
