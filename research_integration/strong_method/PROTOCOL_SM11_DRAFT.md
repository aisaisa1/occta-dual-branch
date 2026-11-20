# PROTOCOL SM11 (DRAFT, not frozen): task-asymmetric adaptation capacity

Status: draft. It is frozen, with a date, after (a) the SM10 screen verdict and (b) the SAR ViT setting has been checked
in SAR's official code. No SM11 run before that.

## Question
VRDD's AUROC comes from a separate detection path. So can the classification path be given more adaptation capacity
(prompts + LayerNorm affine, or + LoRA) to raise ACC, while AUROC is protected because the detection path stays
prompt-only?

## Evidence that motivates it
- Admission cleaning has a low ceiling. U1 (oracle removal of OOD from native admission, single model) gave ImageNet-C
  ACC +0.63. D21/SM10 attack the same lever.
- Rejected knowns: 33.5% of knowns, ACC 38.5%, top-5 69.9%. Many are near misses, which points to representation
  capacity rather than missing data.
- Counter-evidence: SM9 DropPath on the update forward gave −3.15 ACC, so updates are fragile. More capacity can collapse.

## Arms (classification path only; detection path = PO_LR_ALL unchanged; Places365 seed 1; 15 domains)
| Arm | Trainable on refine steps | Optimizer |
|---|---|---|
| `PO_LR` (reference) | 8 prompts | persistent AdamW, lr 0.1 × 6.5 |
| `PO_LR_LN` | prompts + LayerNorm affine of the blocks SAR adapts for ViT (to verify) | prompts as `PO_LR`; LN in a second param group with SAR's ViT lr, persistent |
| `PO_LR_LORA` (optional, only if LN shows ACC gain without collapse) | prompts + LoRA r = 4 on qkv of the last 4 blocks, B initialised to 0 | second param group, lr to be fixed before freezing |

Bootstrap, admission (native or the SM10 gate, whichever is VRDD's classification path at freeze time), loss and β
are unchanged. No tuning on the screen stream.

## Decision rule (to freeze)
- PASS if ΔACC ≥ +0.50 vs the reference classification path, ACC is higher in ≥ 9/15 domains, and no domain collapses
  (domain ACC < reference − 5 pp in any domain counts as a collapse).
- VRDD H is reported with the unchanged detection path. AUROC must be unchanged by construction; this is checked.
- Then held-out streams and seeds 2–3, as in SM10.
