# E0 frozen protocol (2026-11-13, before E0 outcome analysis)

Hypotheses H1/H2/H3 are unproven. This is a bounded, exploratory diagnosis; it is not HGUC/HETU.

## Provenance and population

- Git HEAD at freeze: `990b595e63f14ce80a4fc1c0bd289babaa803888`.
- Primary cache: `E:\DOCO_PREPROCESSING\FULL_TABLE1_CLEAN\P1\{stream}\domains\{index}_{corruption}\samples.npz`; six streams, 15 corruptions, severity 5, seed 1. Require matching `COMPLETE.json`, protocol hash `bdde0a381bc11ce82e822ce9bc46d7a8a8beab32087fc81bd0c2486b2ecb07fd`, 9,984 rows, 4,992 known/4,992 unknown per domain, logits `[9984,1000]`, and path/label agreement. Never pool A0 with P1.
- Mapping: repository `imagenet/robustbench/data/imagenet_class_to_id_map.json`, checked against sorted ImageNet-1K WNIDs and WordNet 3.0 noun offsets from the existing local NLTK corpus. No downloads.
- Canonical WordNet hypernyms include both `hypernyms()` and `instance_hypernyms()`. Among *all* common ancestors select the largest `max_depth` (tie by offset); also compute shortest parent path independently as the minimum of summed upward distances. Similarity is `2*(depth(LCA)+1)/(depth(true)+depth(pred)+2)`; this normalized depth measure, not a perceptual similarity. No information-content metric without valid source frequencies.
- Known errors pooled over all P1 domains define frozen empirical shortest-path tercile cutpoints `q1`, `q2` (discrete nearest-rank quantiles, no utility labels). G1 distance <= q1, G2 q1 < distance <= q2, G3 distance > q2; G0 correct and G4 true unknown. Ties may produce unequal groups. Thresholds are descriptive, not trained to maximize performance.

## Offline tests

- Report group frequency, known ACC, error composition, max-softmax probability, entropy, native negative entropy score, MLS/energy, admission rate, LCA depth, normalized similarity, shortest distance, by OOD stream/corruption/severity and macro by corruption. Include blur failures explicitly.
- Native routing score `max_cos` and raw/source feature distance are **not** present in the primary P1 samples; never substitute entropy for `max_cos` or invent a feature distance. These missing covariates prevent a full H2 adjustment.
- Within each (stream, corruption, batch-position quartile), match G1 to G2 or G3 on standardized MSP, entropy, MLS and energy by nearest neighbor, without replacement, with prespecified calipers: absolute MSP <= .10, entropy <= .50 nats, MLS <= 2 logits, energy <= 2 logits. Report unmatched G1, standardized mean differences before/after, and routing-admission difference as *descriptive*, not update utility. Unknown rows have no true WordNet parent.
- Repeated known physical image IDs across corruptions and streams are not independent; report class-macro summaries and do not use per-row i.i.d. standard errors. Only true paired intervention branches support causal utility analysis.

## Counterfactual (conditional on audited feasibility)

- Fixed development branch: Places365-C P1 severity 5, `glass_blur`, batch 8, with the existing verified boundary after `defocus_blur` and exactly eight prior native P1 batches replayed from archived sample paths. A second distinct domain is needed for any across-domain conclusion; a single branch cannot establish GO.
- Same pre-branch state per arm: model parameters, saved prompt, optimizer, FIFO, source stats, Python/NumPy/Torch/CUDA RNG. Native DOCO objective `forward_and_adapt` only; no surrogate objective or target-label use except HIER-ORACLE selection. P1 transform for every arm.
- Native: unmodified native mask. Other arms: fixed count `k=min(available G1, available G3, 8)` with `k>=2`, selected from routed candidates if feasible. If matched comparator coverage/counts are infeasible, record the feasibility failure and do not interpret unmatched utility as evidence. RANDOM (seed 101), confidence-caliper match to G1, G3 far-error control, HIER-ORACLE G1, HIER-NORM G1 with native realized step norm. HIER-NORM may require post-step rescaling, disclosed as a diagnostic deviation from native optimizer magnitude, never called a new objective.
- Primary utility: held-out delta H using the **native entropy ID score** (harmonic mean of known ACC and ID-positive entropy AUROC); separately report delta ACC, delta entropy AUROC, FR_S, FA_U. Probe = 128 known + 128 unknown selected from cached future batches 20–27, physically disjoint from branch update images, same for all arms. Do not use probe to tune selections.
- Record full per-trial states/hashes, gradient cosine against native (where computable), gradient and realized step norms, effective count, wall time, CUDA peak. Restore state before each arm and prove hash equality. Stop on the first failed gate; preserve logs. No full continual sequence or Table 1.
- Dependence-aware domain bootstrap and held-out cross-validation only if >=3 independent domains/identities with outcome observations. Otherwise report descriptive paired effects with no inferential CI or GO conclusion.

## Decision

GO requires positive incremental utility beyond confidence and random matching in representative independent domains and no material unknown-detection loss. REVISE denotes subset-only or confounded signals with a specific falsifiable next validation. STOP denotes no added utility or material OOD deterioration. If the counterfactual is infeasible, mark Phase D BLOCKED and do not claim H1-H3 supported; decision is REVISE unless the existing valid matched utility evidence independently warrants STOP.
