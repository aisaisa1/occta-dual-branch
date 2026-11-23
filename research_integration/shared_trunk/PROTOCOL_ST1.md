# PROTOCOL ST1 — Shared-trunk decoupled OCTTA on DINOv2-L (FROZEN 2026-11-23, before any GPU run of this code)

Design: DESIGN_SHARED_TRUNK.md. Code: prompt_dino.py (unit tests T1-T7 PASS, CPU). Machine: 5080 only (no 3060 numbers in
any table of this protocol). GPU use needs explicit user approval per stage. Labels are used for offline evaluation only.

## 1. Arms (all on frozen dinov2_vitl14_lc, official linear4 head, DINO eval transform, batch 64, 8 prompts at block k)
| Arm | Adapted | Prediction | Unknown score |
|---|---|---|---|
| B0 | nothing (frozen DINO) | DINO logits | energy (and entropy, reported) |
| B1 = DOCO-DINO | one prompt branch, native DOCO (FILTERED) at k | B1 logits | best of {entropy, energy} on the tuning stream |
| B2 = DOCO-ALL-DINO | one prompt branch, DOCO update on ALL samples at k | B2 logits | energy |
| **S** = shared-trunk decoupled (ours) | two branches on one shared trunk [0,k): p_c FILTERED, p_d ALL | p_c logits | p_d energy |
| B_best | strongest single-branch run | best single run by H over all B1/B2 configs and both scores | |
S's two branches are, by construction, a B1 run and a B2 run on the same trunk; on the grid S is therefore assembled
offline from paired B1/B2 outputs (same seed, same sample order). One combined shared-trunk run (Section 4) checks that the
real two-branch run reproduces the assembly and measures its cost.
Context row only (not a claim of this protocol): DOCO ViT-B (P1) and VRDD ViT-B from the existing 5080 runs.

## 2. Hyperparameter tuning (identical grid and budget for B1 and B2; S gets no extra configs)
Tuning stream: Places365-C dev, seed 1, the 5-domain continual sub-stream 00 gaussian_noise, 03 defocus_blur,
06 zoom_blur, 09 fog, 12 elastic_transform (in this order, no reset). No test stream is touched during tuning.
Grid (per population FILTERED and ALL):
- k (insertion block / shared-trunk depth): {18, 21}; k = 12 is added only if Stage 0 measures peak VRAM <= 15.0 GiB at k=12
- lr (DOCO AdamW, re-created per batch as native): {0.01, 0.03, 0.1}
Fixed at DOCO native values (not tuned): prompts 8, reg beta 0.5, EMA alpha 0.999, warmup 50, GMM pool 512, batch 64,
source statistics = 300 ImageNet-train images in DINO space with DOCO's own selection rule (entropy < log(1000)/2 - 1).
=> 6 configs x 2 populations = 12 tuning runs (+6 if k = 12 is admitted).
Budget rule (fixed now): if Stage 0 timing projects the tuning grid above 20 GPU-hours, drop lr 0.01 first, then k = 21
(never the native lr 0.1).
Selection (on the tuning stream only, frozen now):
- B1 config and score: argmax H. B2 config: argmax H.
- S: classification branch = argmax ACC over FILTERED configs; detection branch = argmax AUROC over ALL configs;
  both branches must share the same k (the shared trunk), so S selects (k, lr_c, lr_d) by H of the assembled pair.
- B_best: argmax H over every single run (both populations, both scores).
Ties (|dH| < 0.05): the larger k (cheaper) wins.

## 3. Screen gate (dev, after selection; Places365-C all 15 domains, seed 1)
GO to the test streams iff all hold:
(a) H(S) - H(B_best) >= +1.0; (b) ACC(S) >= ACC(B1) - 0.3; (c) AUROC(S) >= AUROC(B1) + 1.0;
(d) no domain with H(S) - H(B_best) < -3.0.
SSB-Hard (dev) is run with the same frozen configs and reported, not gated.
NO-GO: stop, report; no re-tuning on the full dev stream.

## 4. Combined-run and cost checks (one run of the real two-branch shared-trunk S on Places365 15 domains, seed 1)
- reproduction: |ACC(S_real) - ACC(S_assembled)| <= 0.3 and |AUROC| <= 0.3 (reported if larger; the real run is reported)
- cost reported: wall-clock per domain, peak reserved VRAM, forward block-evaluations; vs B1 at the same k
- efficiency claim made only if S_real wall-clock <= 1.7 x B1 and peak VRAM <= 15.5 GiB

## 5. Test (only after GO; configs frozen; real two-branch S)
Streams: ImageNet-C test = Textures, iNaturalist, SUN, NINCO; then LAION-C (6 streams). Seeds 1-3, arms B0, B1, B_best, S.
Claim rule (as FREEZE_DB1_SYSTEM): an effect is claimed only if its sign holds on >= 3/4 ImageNet-C test streams and the
LAION-C six-stream mean has the same sign, Holm-corrected paired t-test p < 0.05 over test units (stream x seed).
Report ACC / AUROC / H, FA_U, per domain and per stream; compute and VRAM.

## 6. Stage 0 (GPU smoke, ~1 h, needs approval) — gates before any tuning run
- G0a GPU parity: raw path vs hub lc logits on 64 stream images, max |dlogit| <= 1e-3, argmax identical
- G0b one domain (00 gaussian_noise) B1 at k = 18 and 21 (lr 0.1): completes, finite losses, prompts move, DINO weights
  hash unchanged; record time and peak VRAM; peak VRAM measured also for k = 12 (one batch, forward+backward)
- G0c source statistics file written with hash; sample order of the DINO stream equals the P1 sample list (count gates)
Any failure: stop, move outputs to _blocked_rw, report; no tuning.

## 7. Not in this protocol
Persistent optimizer (VRDD PO_LR), LN adaptation, EcoTTA-style distillation, loss-level decoupling (ROSETTA) — later
ablations under a separate amendment, frozen before their runs.
