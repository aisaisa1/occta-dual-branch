# DESIGN — Shared-trunk decoupled OCTTA on DINOv2 (draft, 2026-11-23; not frozen, no GPU result)

## 1. Literature check (web, 2026-11-23; abstract/HTML level, verify before citing)
| Work | What it does | Consequence for us |
|---|---|---|
| DOCO, Yang et al., CVPR 2026 (arXiv 2604.21772) | single ViT, prompt compensation, ID/OOD split, closed loop | baseline |
| ROSETTA "Mitigating the ID–OOD Tradeoff in OSTTA", Zhao et al., arXiv 2604.01589 (Apr 2026) | names the ID–OOD trade-off; decouples it at the LOSS level in ONE model (BN params; angular loss for csID, l1-norm suppression for csOOD); ResNet-50 on IN-C (TENT+ROSETTA ACC 48.01 / AUROC 57.35); not framed as continual | **the trade-off as a problem statement is not new**. Our claim must be the *parameter/branch-level* decoupling with different populations in the continual setting, and it should be compared or argued against loss-level decoupling |
| UAPA, Hu et al., arXiv 2611.04689 (Nov 2026) | online model + frozen source reference copy for prototype-based detection; LN for ViT; sequential domains | frozen-reference detection exists; our detection branch is *adapted* (ALL population), not frozen |
| LU-OSTTA, Rafi et al., WACV 2026 | unknowns used as adaptation cues; class-conditional energy threshold (full text not readable: 403) | related to the ALL-population detection branch; read before writing |
| EcoTTA (Song et al., CVPR 2023), MECTA (ICLR 2023), SURGEON (arXiv 2503.20354), layer selection for TTA (arXiv 2404.03784), layer-wise auto-weighting (WACV 2024) | memory-efficient TTA: frozen original + light modules, partial/sparse backprop, layer choice | partial backprop alone is **not** novel |
| Searches for "shared trunk + separate detection/classification branches in OCTTA" | no match in 4 searches (not proof of absence) | K2 is the candidate novelty |

## 2. Architecture
```
x -> DINOv2-L/14 blocks [0,k)   frozen, no_grad, computed ONCE per image, cached per row, shared
        |-- raw top [k,24) (no prompt)          -> DOCO anchor (raw CLS, routing) + source-stat space
        |-- top [k,24) + p_c  (FILTERED, DOCO)  -> class prediction (official linear4 head)
        '-- top [k,24) + p_d  (ALL, DOCO-ALL)   -> energy score (unknown detection)
```
Code: `prompt_dino.py` (`SharedTrunk`, `PromptDINO`, `DinoFacade`); native `imagenet/method/doco.py` runs unmodified.
Decisions taken in code (open to change before freeze):
- prompts (8) inserted after CLS at block k; stripped before the head; take-blocks < k come unprompted from the trunk;
- head = official `dinov2_vitl14_lc` linear4 (cat CLS of blocks 20-23 + mean patch of 23);
- DOCO routing prototypes = head columns on the last-block CLS, W[:, 3D:4D];
- DOCO source statistics must be recomputed in DINOv2 space (300 ImageNet-train images, DINO transform) — GPU stage;
- stream input = DINO eval transform (Resize 256 bicubic, CenterCrop 224, ImageNet mean/std) from the image files, as in
  dual_backbone/stage0_infer.py — harness work on the 5080.

## 3a. CORRECTION (2026-11-23): the forward column below is wrong
It assumed one prompted forward per branch. Native DOCO does, per batch and branch: a prompted routing forward on the
whole batch (once a prompt exists) + the adapt forward on x_id + an eval forward on x_ood, i.e. ~2 prompted top passes per
image, plus backward through the top on admitted images (frozen weights: activation grads only, ~1-2x forward).
Per image, in DINOv2-L block evaluations (plain forward = 24), f = admitted fraction (~0.45 FILTERED, 1 ALL), c = 1..2:
  B1(k) = k + 3(24-k) + c*0.45(24-k)        B2(k) = k + 3(24-k) + c*(24-k)
  S(k)  = k + 5(24-k) + c*1.45(24-k)        (trunk + raw path once; 2 prompted passes per branch)
  k=18: B1 38.7-41.4 (1.6-1.7x), S 56.7-65.4 (2.4-2.7x), S/B1 1.46-1.58; separate B1+B2 80.7-89.4 (sharing saves ~27-30%)
  k=21: B1 31.4-32.7, S 40.4-44.7, S/B1 1.29-1.37 (CPU harness test at k=21 measured 1.34)
These are theoretical counts, not GPU runtime. The memory column (T7) is unaffected. `prompt_dino.block_cost` keeps the old
(incomplete) count and must not be quoted.

## 3. Cost (unit test T7, CPU fp32, eager attention = upper bound; GPU SDPA will be lower)
| k | forward block-evals / plain forward (raw + 2 branches) | backprop blocks / branch | saved activations, batch 64 (est.) |
|---|---|---|---|
| 0 (full DOCO-style) | 3.0 | 24 | ~63 GiB |
| 12 | 2.0 | 12 | ~32 GiB |
| 18 | 1.5 | 6 | ~16 GiB |
| 21 | 1.25 | 3 | ~8 GiB |
Reading: full-depth DOCO on DINOv2-L at batch 64 is unlikely to fit a 16 GB GPU; the fair DOCO-DINOv2 baseline must use the
same k (single prompted branch + raw path: forward k + 2(24-k)). Per-branch memory at k=18 is roughly ViT-B full-depth DOCO.
Real peak VRAM must be measured on the 5080 (GPU stage, needs approval).

## 4. Unit tests (`unit_test.py`, CPU, real weights) — ALL PASS (UNIT_TEST_RESULT.json)
T1 raw path == hub lc logits (max err 9.5e-7, same argmax) for k 0/12/18/21/24 · T2 raw features bitwise equal across k ·
T3 k=24 prompted == raw (stripping) · T4 grads only in prompts, trunk/raw cache without grad_fn · T5 subset call bitwise
equal to the full call, no extra trunk compute · T6 native DOCO forward_and_adapt runs, prompts move, DINO bitwise unchanged ·
T7 saved activations shrink monotonically with L-k.
Bug found and fixed before any run: k=24 stripped patch tokens instead of (absent) prompts.

## 5. Arms for the first screen (to be frozen in a PROTOCOL before any GPU run)
- B0 DINO frozen (no adaptation) · B1 DOCO-DINOv2 at k (one FILTERED branch; its own energy as score)
- B2 DOCO-ALL-DINOv2 at k · **S** shared-trunk decoupled: ACC from p_c (FILTERED), score from p_d (ALL)
- k in {18, 21}; Places365 dev, seed 1; metrics ACC / AUROC / H, runtime, peak VRAM.
Optional K3 (EcoTTA-style self-distillation to the raw top output) only as a later ablation: DOCO's L_reg already anchors
relational structure to the raw path.

## 6. Risks
- Decoupling gain on DINOv2 may be small (ViT-B equal-compute H gain: Places +1.72, SUN +0.96, Textures/SSB ~0).
- Large ACC numbers vs DOCO-ViT-B are mostly backbone; the claim is vs DOCO-DINOv2 at equal k.
- Shallow insertion at k ≥ 18 may give prompts too little capacity to compensate low-level corruptions (noise/blur act early).
