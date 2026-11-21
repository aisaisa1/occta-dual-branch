# Interactive dual-backbone ViT (VRDD) + DINOv2: design (2026-11-21; design only, no implementation, no GPU)

Evidence that shapes the design: post-hoc use of a frozen DINOv2 (E1, A/B, E4, E5, E6) and CE distillation from fused
pseudo-labels (E3) gave at most about +0.5 over DOCO + DINO; E3's student gain was mostly absorption of what LOGP already
provides. A new design must therefore (i) let DINO information change the *adapting representation* rather than its labels,
(ii) keep detection isolated from that channel, (iii) need no pseudo-label, and (iv) reduce exactly to VRDD when switched
off. Two backbones or cross-attention are not claimed as novel.

## A. DCP: DINO-conditioned prompts (chosen: simplest falsifiable design)
Flow:
```
x --P1 tf--> ViT-B/16 (adapting, VRDD) <-- prompt tokens P_i = P + g * U(P, D_i)        --> cls logits (classification)
x --tf_D---> DINOv2-L/14 (frozen) --> last-block patch tokens D_i (256 x 1024) ---^
x --P1 tf--> ViT-B/16 detection path PO_LR_ALL (unconditioned, as VRDD)                --> energy (OOD score)
```
- U = one cross-attention read-out: queries = the 8 VRDD prompt tokens (768) -> W_q 768x256 (4 heads x 64); keys and values
  = DINO last-block patch tokens (1024) -> W_k, W_v 1024x256; output W_o 256x768. g = 8 x 768 gate, **initialised at 0**,
  so at the start DCP is exactly VRDD. Trainable: P (6,144), W_q, W_k, W_v, W_o (about 0.92 M), g (6,144). DINO frozen, no
  gradient. The DINO input tensor is derived from the ViT input in-graph (undo Normalize 0.5, Resize 256 bicubic,
  CenterCrop 224, ImageNet normalisation), checked against the DB0 cache (max |d logits| <= 0.05) before any run.
- Objective and gradient flow: VRDD's own label-free refine loss, unchanged: L = L_stat(batch CLS moments vs source
  moments) + beta * L_reg(similarity structure of prompted vs raw ViT features), on natively admitted samples only, one
  persistent-AdamW step per batch (P at lr x 6.5 as VRDD; U and g at the native lr, no scale; fixed before any run).
  Gradients reach U through the conditioned prompts; DINO receives none. No pseudo-label, no target label.
- What differs from conventional cross-attention / adapters: the queries are the fast learner's own state (the
  persistent prompts that carry domain memory), the key/value source is a heterogeneous frozen model, and the read-out is
  trained only by source-moment alignment, i.e. DINO semantics are used to make each corrupted sample's ViT features
  source-like (per-sample corruption compensation), not to copy DINO's decisions. Closest prior idea: CoCoOp's
  image-conditional prompts (same backbone, supervised training). Detection stays on the unconditioned path, so unknown
  images cannot shape the OOD score through U.
- Risks: (1) semantic collapse: per-sample offsets can satisfy batch moments without class content (moment hacking);
  monitors: prediction-histogram entropy, per-sample feature variance vs source, ||g||; L_reg resists it but anchors to the
  corrupted raw structure. (2) Confirmation bias: none from labels; routing still decides the training set. (3) Unknown
  contamination: about 26% of admitted samples are unknown (audit R) and train U. (4) Continual drift: U is persistent
  across domains like the prompts.
- Cost: per image one extra DINOv2-L forward (about 4.6x a ViT-B forward, no grad) plus a negligible 8 x 256 attention;
  backward only through ViT-B as in VRDD. Total about DOCO + DINO inference (about 5.6x DOCO forward FLOPs). VRAM: VRDD
  6.2-7.5 GiB + DINOv2-L fp32 weights 1.2 GiB + no-grad activations: about 9-10 GiB on the 16 GB 5080.
- Ablations / attribution (mandatory): g fixed at 0 (= PO_LR, parity); **shuffled conditioning** (D_i of another image in
  the batch: tests per-sample semantics vs a generic offset); CLS-only conditioning (1 token) vs patch tokens; DOCO_DCP
  (same module with the native optimizer: VRDD specificity); DOCO + DINO and VRDD + DINO LOGP (E1) as system baselines.
- Hypothesis H_DCP (falsifiable, dev only): DCP student alone >= PO_LR + 1.0 ACC **and** DCP + DINO (LOGP) >= DOCO + DINO
  + 1.0 ACC and + 1.0 H, and shuffled conditioning < DCP by >= 0.5 ACC (otherwise the gain is not semantic).
- Smoke and GO/NO-GO before full dev: S1 parity: g frozen at 0 reproduces PO_LR bitwise on Places365 domain 0; DINO input
  parity vs DB0 cache. S2 pilot: Places365 domains 0-1, DCP vs PO_LR: continue to full dev only if mean dACC >= +0.3, no
  domain below -1.0, prediction-histogram entropy not below 90% of PO_LR's, ||g|| finite. Full dev: H_DCP gates; NO-GO
  stops DCP (it does not stop architecture B).
- Implementation risk to check first: DOCO inserts one shared prompt tensor for the whole batch; per-sample prompts need a
  harness copy of the prompt-insertion forward (no upstream change), with a parity test.

## B. BTX: bidirectional token exchange (not chosen)
Cross-attention adapters inside ViT blocks 6 and 9 reading DINO blocks 12 and 18, plus LoRA adapters inside DINO trained
with a cross-branch consistency loss (co-training); classification head on exchanged tokens, OOD score = disagreement-
weighted energy. Trainable about 5-8 M (adapters + LoRA). Loss: L_stat + L_reg on ViT, symmetric KL consistency between
branch predictions on admitted samples. Risks: confirmation bias (consistency between two adapting models), collapse to
agreement, unknown contamination of the consistency term, DINO drift; cost: DINO backward (about 3x more than A).
Not chosen: higher drift and bias risk, closer to conventional cross-attention fusion and co-training, harder attribution.

## Novelty (honest)
Relative to ViDA (adapter branches inside one backbone, closed set), CDIM (frozen DINO + CLIP, logit-level info-max, closed
set), static multi-backbone fusion (retrieval, horizontal fusion, deepfake) and DOCO (shared static prompts + routing): DCP
is new only as the combination "fast learner's prompts query a frozen heterogeneous semantic model, trained by label-free
source-moment alignment, detection isolated". The claim stands only if the shuffled-conditioning and DOCO_DCP controls
show the effect. Otherwise it is an engineering variant.
