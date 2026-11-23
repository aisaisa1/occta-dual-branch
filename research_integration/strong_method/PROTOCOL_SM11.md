# PROTOCOL SM11 (FROZEN 2026-11-23, before any SM11 run): task-asymmetric adaptation capacity

Supersedes PROTOCOL_SM11_DRAFT.md. Freeze preconditions met: (a) SM10 verdict = FAIL (+0.12 ACC, screen +0.30);
VRDD classification path therefore keeps native routing; (b) SAR ViT setting checked in the official code
(github.com/mr-eggplant/SAR, sar.py collect_params / main.py, fetched 2026-11-23): LayerNorm weight+bias of ViT-Base
blocks 0-8 (blocks.9/10/11, names containing "norm." and the final "norm" skipped), SGD momentum 0.9,
lr = 0.001/64 x batch = 0.001 at batch 64. SAM (sharpness) and SAR's entropy filter are NOT borrowed (only the
parameter set and the base step).

## Question
Can the classification path get more adaptation capacity (prompts + LN affine) to raise ACC, while AUROC is protected
because the detection path (PO_LR_ALL) stays prompt-only and untouched?

## Arms (classification path only; harness run_sm11.py = copy of run_sm8.py + LN; run_sm8 untouched)
| Arm | trainable on refine steps | optimizer |
|---|---|---|
| PO_LR (reference, existing 5080 run) | 8 prompts | persistent AdamW, lr 0.1 x 6.5 |
| PO_LR_LN3 | prompts + 36 LN tensors (blocks 0-8, norm1/norm2, weight+bias) | prompts as PO_LR; LN: persistent SGD m 0.9, lr 1e-3 (SAR), wd 0 |
| PO_LR_LN4 | same | LN lr 1e-4 (second preregistered point) |
- Same loss (L_stat + 0.5 L_reg on the native admitted set), one joint backward per refine step; LN and prompts step on
  the same gradient. Bootstrap (stream batch 0, 50 steps) native with LN frozen (bitwise batch-0 parity gate unchanged).
- L_reg anchor ("raw" features, forward_raw_features) is computed with the ORIGINAL LN values, i.e. the raw frozen
  backbone as in DOCO; routing on refine batches uses the prompted forward with adapted LN (the arm's own routing).
- LN values + SGD momentum persist across domains (ln_state.pt, hash in COMPLETE.json). The compact boundary checkpoint
  is written with the original LN values swapped in (it stores prompts only, unchanged format).
- Detection path: existing 5080 PO_LR_ALL seed-1 run, unchanged; AUROC of VRDD therefore unchanged by construction
  (checked: paired.py with det_arm PO_LR_ALL).
- LoRA arm: not part of this freeze.

## Screen (5080, Places365 dev, seed 1, 15 domains)
- Selection: the LN arm with the higher mean ACC is selected (dev selection, stated now).
- PASS iff selected arm: dACC >= +0.50 vs PO_LR (5080, seed 1), ACC higher in >= 9/15 domains, and no domain collapse
  (domain ACC < PO_LR - 5 pp).
- Reported regardless: per-domain ACC, VRDD H with PO_LR_ALL energy (paired.py), LN drift norm per batch, runtime/VRAM.
- If PASS: separate amendment before held-out streams and seeds 2-3 (same arm, no retuning). If FAIL: recorded,
  direction closed.
- Ceiling context (stated before results): admission-side levers capped at ~+0.6 (U1); SM9 DropPath -3.15 shows
  update fragility.
