# PROTOCOL DB0: dual-backbone stage 0, inference only (frozen 2026-11-20, before any DB0 run)

## Question
Is it worth building a task-decoupled system with a **stronger classification backbone** (self-trained, gated by the
detector) and a **second backbone for OOD scoring** (DINOv2, fused with VRDD's detection energy)? Stage 0 decides with
frozen models only (no adaptation), on the 5080, against the 5080's own DOCO and VRDD seed-1 runs.

## Inputs
- Streams: Places365 (far OOD) and SSB-Hard (near OOD), P1 sample lists (same samples and order as every arm).
- Candidates, each with its own official eval transform, pretrained weights unchanged:
  - classification: ViT-B/16 augreg2 (our backbone, source-only reference), ViT-L/16 augreg, ViT-L/14 CLIP
    (openai ft in12k→in1k), ConvNeXt-L in22k, DINOv2-B/14 + linear head, DINOv2-L/14 + linear head (`torch.hub`);
  - detection: DINOv2-B/14 and -L/14 linear-head energy, and the two ViT-L.
- References (5080, seed 1): DOCO = P1 cache; VRDD = `PO_LR` prediction + `PO_LR_ALL` energy. For SSB-Hard these are
  produced first (build_p1 ssb_hard, then PO_LR and PO_LR_ALL seed 1).

## Measurements (`stage0_analyze.py`, labels for evaluation only)
Per stream, mean over 15 domains:
- source-only ACC and energy AUROC of every candidate;
- error correlation ρ with VRDD's classification path;
- ACC of the probability average VRDD + candidate (a compute-2× ensemble);
- fused AUROC: rank(VRDD detection energy) + rank(candidate energy), unweighted, no tuning.

## Go / no-go (frozen)
- **G-CLS (go to stage 1: self-training on a stronger classification backbone):** some candidate has source-only ACC
  ≥ VRDD ACC − 1.0 on Places365 **and** on SSB-Hard. Self-training on top of it then plausibly exceeds VRDD by a wide
  margin; the table must then also contain DOCO on that same backbone.
- **G-DET (go to fusion as VRDD's OOD score):** some detector gives fused AUROC ≥ VRDD AUROC + 1.0 on SSB-Hard **and**
  ≥ VRDD AUROC − 0.3 on Places365.
- **G-ENS (info, not a go):** a cross-backbone ensemble ACC above VRDD by ≥ 1.0 with ρ < 0.75 would show complementary
  errors. It is compared with C1 (same-backbone ensemble) before any claim.
- If neither G-CLS nor G-DET passes, the dual-backbone direction is dropped and reported as negative.

## Compute
Inference only, about 30–60 min on the 5080 for 6 models × 2 streams. Reported per model: params and seconds per
domain. Any later method must be compared at matched compute.
