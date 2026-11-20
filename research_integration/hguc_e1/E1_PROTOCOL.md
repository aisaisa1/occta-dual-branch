# E1 frozen exploratory protocol, 2026-11-13 (before E1 GPU outcomes)

Objective: screen whether **real WordNet class relations** add useful direction information to the unchanged native-routed DOCO/P1 prompt update beyond flat source-anchor and shuffled-taxonomy controls. E0-B near-only admission is not repeated. This is a source-only directional constraint diagnostic, not an HGUC/HETU method.

## Inputs and provenance

- P1 checkpoint and exact state after the native prefix are the validated E0-B pre-intervention checkpoints for Places365/ImageNet-C severity 5: glass blur batch 3, defocus blur batch 1, shot noise batch 3. Every arm in a domain restores the same mutable prompt, saved prompt statistics, optimizer state, FIFO, source mean/std and Python/NumPy/Torch/CUDA RNG. Verify original cached prefix parity and exact E0 checkpoint SHA256, and recompute the **same native ID mask** before each arm. Source and target transforms are respectively the existing Timm source transform and P1 target `CenterCrop(224)+ToTensor()+Normalize(.5,.5,.5)`.
- `D:\audit\visual_cluster_audit\embeddings\native_source_prototype.npy` (20,000 × 768), `native_source_calibration.npy` (10,000 × 768) and `SOURCE_SELECTION.csv`, plus `D:\audit\visual_cluster_audit\feature_analysis\native_class_prototypes.npy` (1,000 × 768), have existing source-only, checkpoint-bound SHA256 provenance. Verify hashes/shapes and mapping against E0's WordNet 3.0 export. No target label is used in anchor selection or optimization.
- Seed 1505 selects 12 distinct ImageNet source class indices; for each choose the first calibration-pool image by row number, verify its SHA256 at `E:\DOCO`, and use its cached *raw* CLS feature as the reference. The calibration pool is disjoint from the 20/class prototype pool. The source image is forwarded with the trainable prompt for the intervention; no repeated extraction of source raw features.
- One label-free P1 native-routed update batch and the same disjoint 128-known/128-unknown E0 probe per domain. Source calibration labels are allowed; no target label enters update selection, risk, gradient, or threshold.

## Fixed risk and arms

Let `z_k` be L2-normalized class-k source prototype, `f_i^0` the cached raw CLS of clean source image i with known source class c_i, and `f_i(p)` its live prompted CLS. Select one frozen rival j_i per source class:

- Flat rival: maximum `z_c·z_j` among all j != c.
- Hierarchical rival: minimum WordNet noun shortest upward-common-ancestor path distance from c to j; tie by deepest common ancestor (maximum depth over all valid paths), then maximum `z_c·z_j`, then smallest index. Direct and instance hypernyms are included. This is a *closest-leaf rival conditioned on the source taxonomy*, not a target parent pseudo-label.
- Shuffled rival: the identical rule after permuting the 1,000 class-to-WordNet-node assignment with seed 1511, retaining the class prototypes and image labels. This breaks true taxonomy while keeping the same scoring complexity and one rival per source image.

For each rival set R, `m_i(p;R)=cos(f_i(p),z_c)-cos(f_i(p),z_{j_R})` and `m_i^0(R)=cos(f_i^0,z_c)-cos(f_i^0,z_{j_R})` (detached). `risk_R(p)=mean_i 0.1*softplus((m_i^0(R)-m_i(p;R))/0.1)`. This smooth reference-margin barrier can push margins above their raw source references; it is not an exact hard constraint or guaranteed source accuracy. The hierarchy arm is **ancestor-conditioned rival margin preservation**, not a direct parent-logit or target pseudo-label objective. Report source margin shortfall/violation rates for both real hierarchy-selected rivals and flat rivals on the same 12 source images before/after every arm. Multi-parent paths and unequal depths are handled by the path/ancestor definitions, not by an arbitrary radius of 2.

The native target gradient is `g_N=∇_p L_DOCO` on the same routed images. The modifier is `g_R=∇_p risk_R` on source-only images. For A2/A3/A4, use `g_total = g_N + (0.25 ||g_N||/(||g_R||+1e-12)) g_R` with the scalar detached. This has the operational meaning `L_DOCO + stopgrad(lambda_R)*risk_R` for that step; it does **not** identify independent latent domain/semantic gradients. A passive hook adds the source gradient to the original native `forward_and_adapt` backward before the original AdamW step. Zero/non-finite `g_R` blocks the arm. The base native objective and optimizer-step count remain unchanged. Source-risk weights are fixed by the 0.25 gradient ratio, not target-label tuning.

| Arm | Intervention |
|---|---|
| A0 | Native P1, unchanged |
| A1 | Native update, posthoc norm-only rescale to A3 live prompt-step norm; no direction change |
| A2 | Flat source-rival risk |
| A3 | Real WordNet source-rival risk |
| A4 | Shuffled WordNet source-rival risk |

All arms retain the full native admission mask, including native unknown contamination, and execute one refine step. A1 is a post-optimizer diagnostic and must not be described as native optimizer behavior. Report native and total gradient angles, source risk-gradient norms, live optimizer step norms and saved-EMA prompt displacement (alpha .999); equal gradient norms do not imply equal AdamW steps.

## Outcomes and decision

Pre/post held-out known ACC, ID-positive *negative-entropy* OOD AUROC, harmonic H, read-only FIFO/KMeans FR_S/FA_U, source ancestor-conditioned and flat leaf-margin violation/shortfall, runtime, VRAM, and native-admitted count. Every domain uses the same P1 state and fixed E0 probe identity/order; no target-label threshold fitting. First run glass blur as a bounded end-to-end validity gate; only then defocus and shot noise. These share seed 1 and Places365 OOD, and prior E0 probe identities, so three branches cannot justify an inferential CI or novelty.

GO requires A3 > A2 and A4 with comparable actual displacement, consistently positive held-out H and no material AUROC/FA_U harm across representative domains. REVISE if effects are mixed, flat-equivalent or taxonomy-specific only in a subset. STOP only with adequate replicated negative evidence. Block on invalid source provenance, zero source gradient, native route/state mismatch, non-finite metrics, or a crash.

## Commands

```powershell
$py = 'C:\Users\s2\cl try\DOCO\reproduction_setup\.runtime\mamba\envs\doco\python.exe'
& $py -B -m unittest research_integration.hguc_e1.test_math -v
& $py -B -m research_integration.hguc_e1.run_e1 --domain glass_blur
& $py -B -m research_integration.hguc_e1.run_e1 --domain defocus_blur
& $py -B -m research_integration.hguc_e1.run_e1 --domain shot_noise
```
