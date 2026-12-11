# PILOT_TRIADE_LP (frozen before any LP number; CPU, 3060 stored logits)

Line: TRIADE only. PACE is unchanged and serves as the comparator. The base is T = TRIADE+DINOv2+K2, because the 3060 has no
MLL2 runs. The 5080 port to T-M1 follows only on GO.

## Hypothesis

TRIADE scores every sample alone. Its population tools so far are K2, which works on diagonal moments, and FC (SM15), which
works on the full covariance. Neither uses the *relations between samples*.

Label propagation (Zhou et al. 2003) is the operator that carries MIFOMO's gain (Paeedeh et al., Neural Networks 2027,
Table 19: source model + LP already beats the prior SOTA on all four targets). In open-set CTTA it can be used
**causally**: on a graph over the current batch plus a memory of recent samples, it propagates both
- the class evidence (as in LAME, Boudiaf et al. CVPR 2022, closed-set), and
- the unknown evidence.

Expectation: samples of one OOD dataset are neighbours of each other, so smoothing the unknown score separates near-OOD
(ssb_hard, ninco) better. Risk: in mixed neighbourhoods the score is diluted.

## Operator (per batch of 64, in stream order, memory carried across domains)

Nodes are the last 448 processed samples plus the current 64 (n <= 512). Only the current rows are output. Memory rows keep
their own **un-propagated** Y0 and s0, so there is no feedback loop.

- Node feature h, L2-normalised, one of:
  - `vit`: the K2(V) feature recovered as (L - b) pinv(W)^T, minus the source mean;
  - `dino`: sqrt(softmax(DINOv2 logits)), i.e. the Hellinger embedding.
- Graph: cosine similarity, the 10 nearest neighbours per row, weights max(cos, 0), symmetrised (W + W^T)/2, then
  A = D^-1/2 W D^-1/2.
- Propagation: F = (1 - a)(I - a A)^-1 [Y0 | s0], solved exactly.
  - Y0 = softmax((logsm K2(V) + logsm D)/2), the TRIADE fused class distribution.
  - s0 = Z(lse K2(A)) + Z(lse D), the TRIADE unknown score (higher means known).

Arms:

| arm | class | score |
|---|---|---|
| T | argmax Y0 | s0 |
| T-LPc | argmax F[:, :1000] | s0 |
| T-LPs | argmax Y0 | F[:, 1000] |
| T-LP | argmax F[:, :1000] | F[:, 1000] |
| PACE | as in PILOT_TRIADE_FC | as in PILOT_TRIADE_FC |

## Stage D: development (IN-C Places365 seed 1 only, the dev stream)

The grid is fixed in advance: feature in {vit, dino} x a in {0.5, 0.9}. The memory of 448 and k = 10 are fixed and not
tuned. The selection rule is decided now: the config with the highest mean H of T-LP over the 15 domains wins. A tie within
0.01 goes to the smaller a.

The chosen config is written to `logs/pilot_triade_lp_dev.json`, which **must be committed before stage C runs**. The script
refuses to run otherwise.

Gate G0: T on Places seed 1 equals the PILOT_TRIADE_FC T rows, max |d| <= 1e-9.

## Stage C: confirmation (frozen config; data never used for LP)

Decision set:
- IN-C sev 5: 5 streams (textures, inaturalist, sun, ssb_hard, ninco) x seeds 1-3. Unit = stream x domain, seed mean, so 75
  units. CI95 = cluster bootstrap over 15 stream-seed clusters, B 10000, seed 0.
- LAION-C int 3: seeds 1-3, 36 units.

GO if all hold:
- C1: IN-C T-LP - T mean dH >= +0.50, CI lower > 0, wins >= 45/75.
- C2: IN-C T-LP - PACE mean dH >= +0.30.
- C3: LAION T-LP - T mean dH >= 0, and T-LP - PACE >= +0.30.

Reported whatever the verdict:
- the components (T-LPc, T-LPs);
- near-OOD versus far-OOD dAUROC;
- ACC, AUROC and H for every arm;
- runtime of the operator (ms per batch).

If GO: port to T-M1 on the 5080 with the same frozen config, held-out on LAION-C intensity 1, using the logits from SM15
stage 2 (no extra GPU). If NO-GO: the relational level is closed, and the population hierarchy for TRIADE ends at
K2/FC.

## Code and run (run by the user in their own terminal)

`strong_method/diag/pilot_triade_lp.py`. Modes:
- `smoke`: 2 domains, gate G0 only;
- `dev`;
- `job <imagenet_c|laion_c> <seed>`;
- `report`.

Outputs go to `logs/pilot_triade_lp_*`.
