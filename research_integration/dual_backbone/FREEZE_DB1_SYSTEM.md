# FREEZE: VRDD + DINOv2 system vs DOCO (2026-11-22, before any test-stream DINO inference or fusion)

Requested by the user on 2026-11-22: system-level comparison VRDD + DINO vs DOCO on the DOCO OCTTA protocol, with VRDD
(no DINO) and DOCO + DINO as controls. Machine: **RTX 3060 only** (all adapting runs already exist there for seeds 1-3;
DINOv2-L/14 + linear head downloaded once with the user's approval). No 5080 number enters these tables.

## Frozen configuration (selected on dev in E1 / Amendment D1, unchanged)
- Second backbone: `dinov2_l14_lc` (torch hub facebookresearch/dinov2, DINOv2-L/14 + official linear head), frozen, no
  adaptation, no target labels. Transform: Resize(256, bicubic), CenterCrop(224), ToTensor, ImageNet mean/std (DB0).
  fp32, TF32 off, logits stored as float16 (as DB0).
- Images and order: exactly the `paths` of each domain's P1 cache (stream order, batch b = samples [64b, 64b+64)).
- Classification: **LOGP** = (log_softmax(L_base) + log_softmax(L_dino)) / 2, argmax.
- Detection: **ZRUN** = RunningZ(energy(L_det)) + RunningZ(energy(L_dino)); RunningZ is causal (batch b standardised with the
  EMA statistics of batches < b, momentum 0.99, first batch of the stream uses its own statistics), one RunningZ pair per
  stream carried across domains (continual), reset per stream and per seed.
- Base logits: VRDD + DINO: L_base = PO_LR, L_det = PO_LR_ALL (VRDD-2x detector). DOCO + DINO: L_base = L_det = DOCO+P1.
- No weight, momentum, rule or candidate is changed after this note. Fixed-weight controls of D1 are not re-selected here.

## Arms (paired, same samples)
| Arm | backbones | classification | detection |
|---|---|---|---|
| DOCO+P1 (baseline; DOCO's own code with P1 preprocessing) | ViT-B | DOCO logits | DOCO energy |
| VRDD (VRDD-2x, method-level) | ViT-B | PO_LR | PO_LR_ALL energy |
| DOCO + DINO (system control) | ViT-B + DINOv2-L | LOGP | ZRUN |
| VRDD + DINO (system) | ViT-B + DINOv2-L | LOGP | ZRUN |
| DINO alone (reference) | DINOv2-L | DINO logits | DINO energy |
DOCO seed 1 = P1 cache, seeds 2-3 = harness A0 (as in all 3-seed tables). Seeds 1-3 for every arm.

## Streams
- ImageNet-C (sev 5, 15 domains, 9,984 samples per domain): dev = Places365, SSB-Hard (used in selection, reported
  separately); **test = Textures, iNaturalist, SUN, NINCO**.
- LAION-C (sev 3, 6 domains): all six streams are test.

## Metrics (per domain, then mean over domains; then mean +- std over seeds)
ACC on knowns; AUROC (known = positive); H = per-domain harmonic mean of ACC and AUROC; FA_U = fraction of unknowns admitted
to adaptation; FR_S = fraction of knowns rejected (both from the adapting arm's routing: fusion does not change routing);
runtime per domain and peak reserved GPU memory (adapting arm from metrics.json, seeds 2-3; DINO measured in its own pass;
system = sum; all RTX 3060).

## Statistics (planned, no selection on them)
Per comparison (VRDD+DINO vs DOCO+P1 = primary; VRDD+DINO vs DOCO+DINO; VRDD vs DOCO+P1; DOCO+DINO vs DOCO+P1), over
(stream, domain) units with seed-averaged values: paired t-test, Wilcoxon signed-rank, sign test, 95% bootstrap CI of the
mean difference (10,000 resamples, seed 0); Holm correction over the four comparisons per metric (ACC, H). Also per-seed
paired t-test over the 3 seed means (n = 3, reported, low power).

## Claim rules (Amendment D1)
An effect is claimed only if its sign holds on >= 3/4 ImageNet-C test streams and the LAION-C six-stream mean has the same
sign, and the Holm-corrected paired t-test p < 0.05 on the test units. System-level claims (two backbones, about 5-6x
compute) are reported separately from method-level claims (VRDD vs DOCO, one backbone).

## Implementation notes (2026-11-22, before any test-stream logit was computed)
- DINOv2 downloaded once on the 3060 with the user's approval (torch hub facebookresearch/dinov2 main, dinov2_vitl14_pretrain.pth
  1,217,586,395 B, dinov2_vitl14_linear4_head.pth 20,485,159 B; 309,489,640 params) into reproduction_setup/.runtime/torch-cache.
- The env `doco` is Python 3.9; dinov2/layers/attention.py and block.py use `float | None` annotations (Python 3.10). Added
  `from __future__ import annotations` to those two files (originals kept as *.orig_py310): annotations are no longer evaluated,
  the computation is unchanged. xFormers is not installed, so DINOv2 uses its standard attention path.
- Smoke (dev, ImageNet-C Places365 domain 0): 311.6 s, peak 3.26 GiB, DINO ACC on knowns 55.31%. Pure GPU throughput is
  0.030 s/image (fp32, TF32 off), i.e. the 3060 is GPU-bound at about 300 s per 9,984-sample domain; precision is not changed.
- Analysis script final_system.py tested end-to-end on synthetic DINO inputs (scratchpad), no real test-stream values seen.

## Amendment S1 (2026-11-22, user request, before any test-stream DINO logit was analysed; reporting only)
- Clarification: in the frozen system DINO is used in BOTH branches (classification LOGP and detection ZRUN), not only in
  detection.
- Decomposition rows added (reported, never used for selection): "+DINO det-only" (classification = ViT-B arm, detection =
  ZRUN) and "+DINO cls-only" (classification = LOGP, detection = ViT-B energy), for DOCO and VRDD.
- 2x2 analysis on knowns of the test units: cells V+D+, V+D-, V-D+, V-D- (VRDD / DOCO ViT-B correct or wrong); per cell the
  share of knowns, the share DINO alone classifies correctly, and the share correct after VRDD+DINO / DOCO+DINO fusion; net
  exclusive VRDD advantage. Tests the overlap hypothesis for the shrinking VRDD-DOCO margin after fusion. Output
  FINAL_SYSTEM_2X2.csv and a section in FINAL_SYSTEM_TABLES.md.
