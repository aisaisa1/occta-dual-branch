# PROTOCOL DB1-DEV: boosting the VRDD + frozen-DINOv2 fusion on dev streams (frozen 2026-11-21, before any DB1 run)

## Why
DB0 (5080, seed 1) showed a frozen second backbone is complementary to VRDD: VRDD + DINOv2-L/14 (probability average)
gives ACC 69.95 (Places) / 70.20 (SSB-Hard) vs VRDD 66.09 / 66.38 and DOCO 65.48 / 65.33, error correlation rho 0.51
(same-backbone ensemble C1: rho ~0.82, ACC +0). G-DET passed via DINOv2-L (SSB-Hard fused AUROC 69.12 vs 66.50).
DB0 weaknesses: (1) the frozen DINOv2 itself degrades under corruption (ACC 62.21); (2) the 50/50 weights ignore per-sample
reliability; (3) fused AUROC on far OOD does not improve (86.28 vs 86.55); (4) the DINOv2 OOD score uses logits only;
(5) DB0's rank-sum fusion ranks the whole domain at once, i.e. it is offline, not an online OCTTA score.

## Dev / test split (binding)
- **Dev (all tuning and selection):** Places365 and SSB-Hard, ImageNet-C, 15 domains, seed 1, 5080. These streams were
  already used to select DINOv2-L, so they are no longer test streams.
- **Test (never looked at before the freeze of the selected configuration):** Textures, iNaturalist, SUN, NINCO
  (ImageNet-C), all six LAION-C streams, CIFAR-10-C pilot; seeds 1-3. A configuration is frozen in a separate
  FREEZE note before any test-stream run of it.
- Labels are used only for evaluation, except labelled **source** (clean ImageNet train/val) data, which every method may use
  (DOCO already uses 300 source images for its statistics).

## Stages
- **E1 (CPU, from existing logits; `db1_e1_fusion.py`).** Fusion rules without training:
  - classification: `P50` (probability mean, = DB0), `LOGP` (mean log-probability), `CONF` (per-sample weights
    w_b proportional to exp(-entropy_b)), `MINENT` (per sample, the branch with lower entropy);
  - detection: `RANK` (DB0 rank-sum, offline reference only), `ZRUN` (each branch's energy z-scored with running mean/var
    from previous batches only, EMA momentum 0.99, carried across domains, summed), `ZRUN_W` (as ZRUN with fixed a-priori
    weights VRDD 2/3, candidate 1/3; data-driven weights would need labels), `ENS_MSP` (MSP of the fused probability), `ENS_NEGENT` (negative entropy of the fused probability);
  - every rule is computed for VRDD + candidate and for **DOCO + candidate** (attribution control);
  - candidates: dinov2_l14_lc (primary), vitl14_clip, vitl16_augreg.
- **E4 (GPU ~1 h, then CPU):** DINOv2-L penultimate features of the dev streams and of 5,000 clean source images;
  OOD score = kNN (k=50, cosine) distance to the source feature bank, fused with VRDD energy by ZRUN.
- **E2 (GPU, 5080 only):** test-time adaptation of the DINOv2 branch (LayerNorm affine or LoRA r=4 on qkv of the last
  4 blocks), loss = cross-entropy to the **fused** pseudo-label on samples the fused detector admits as known, one step
  per batch, AdamW persistent. Separate protocol amendment with exact hyper-parameters before it runs.
- **E3 (GPU):** VRDD prompt update additionally distilled from the fused pseudo-label (same admission). Separate amendment.

## Selection rule (dev, frozen)
Primary metric: mean over the 30 dev domains of H = 2·ACC·AUROC/(ACC+AUROC), with ACC from the classification rule and
AUROC from an **online** detection rule (RANK is excluded from selection). A stage's best configuration replaces the
current one only if it improves dev mean H by >= +0.30 and dev mean ACC does not drop by more than 0.10.
Compute is always reported (params, s/domain) next to C1 (DOCO 4x ensemble).

## Final test (after freeze)
Paired against DOCO+P1, DOCO + same frozen candidate with the same rules, VRDD-K1, and C1; per-stream means of
ACC / AUROC / H over seeds 1-3; claim only effects whose sign holds on >= 4/5 ImageNet-C test streams.
