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

## Amendment D1 (2026-11-21, after E1 on dev, before any test-stream run)
- **E1 result (5080 seed 1, dev):** best online combination for VRDD + dinov2_l14_lc is `LOGP+ZRUN`, dev H 73.76
  (P50+ZRUN 73.45: +0.31, ACC 70.63 vs 70.08; BASE+BASE 70.59). Per the selection rule (>= +0.30, ACC not lower) it
  replaces P50+ZRUN, with a margin of only +0.01 above the threshold. ZRUN (online) matches or exceeds RANK (offline):
  77.90 vs 77.70. `CONF` (per-sample confidence weights) is worse than LOGP (ACC 69.09 vs 70.63).
- **Attribution finding:** with the same rule, DOCO + dinov2_l14_lc reaches ACC 70.47 / H 73.40; VRDD's margin over DOCO
  shrinks from +0.83 ACC (single backbone) to +0.16 ACC / +0.36 H. Post-hoc fusion is method-agnostic, so it cannot be
  the contribution; stage E3 (fusion inside the adaptation) is the main candidate.
- **Correction of the final-test rule:** the ImageNet-C test streams are four (Textures, iNaturalist, SUN, NINCO). The
  "sign holds on >= 4/5 streams" rule is replaced by: sign holds on >= 3/4 ImageNet-C test streams **and** the LAION-C
  six-stream mean has the same sign.
- **Fixed-weight controls (added):** any adaptive weighting must beat the best fixed weights selected on dev:
  classification LOGP with weight w_V in {0.25, 0.50, 0.75}, detection ZRUN with w_V in {1/3, 1/2, 2/3}.
- **Analysis A/B (CPU, `db1_ab_complementarity.py`, information only):** 2x2 correctness table of VRDD vs DINOv2 on
  known samples, oracle-selection ceiling, AUROC of label-free signals for picking the correct branch on disagreements,
  and per-branch contribution to known/unknown separation. Used only to decide whether a reliability-weighting
  mechanism is worth building; never to select a configuration.
- **Related work found (verified):** CDIM, "Bridging CLIP with DINO: Cross-Modal Information Maximization for Online
  Test-Time Adaptation", arXiv 2611.04489 (NeurIPS 2026): frozen DINO + CLIP logit ensemble, gated info-max, closed set.
  A frozen DINO second branch is therefore not claimed as new; the open-set / dual-task use is the distinguishing axis.

## Amendment D2 (2026-11-21, before any E4 run)
E4 settings fixed before extraction: source bank = 10 clean ImageNet-**train** images per class (first files of each
class folder in sorted order; 10,000 images; ImageNet val is excluded because its clean images are the test ID samples),
K = 10 (k-th nearest cosine similarity, higher = known), DINOv2-L/14 CLS features (backbone of dinov2_vitl14_lc). This
replaces "5,000 images, k = 50" of the original E4 line (with 5 images per class, k = 50 would always cross classes).
Fusion rules reported: KNN alone, ZRUN(base energy, kNN), ZRUN(base energy, candidate energy, kNN); classification
fixed to LOGP (D1). Selection by the dev rule above, against the D1 configuration (ZRUN_E).

## Amendment D3 (2026-11-21, after E4, before any E5 run)
- **E4 result (5080 seed 1, dev):** kNN to a clean source bank is weak (KNN AUROC 73.35 < BASE 76.53);
  ZRUN_E_KNN H 73.91 vs ZRUN_E 73.76 (+0.15, below the +0.30 rule) -> D1 configuration kept. DOCO + cand gains the same
  (+0.27), so it is not attributable to VRDD.
- **Stage E5 added (CPU, `db1_e5_graph.py`):** causal target-memory graph on the E4 DINOv2-L features. Memory = FIFO of
  M = 4096 earlier samples flagged known by the D1 detector (z > 0), carried across domains; K = 10 cosine neighbours,
  softmax weights with tau = 0.05. Classification GRAPH = LOGP + beta * log p_graph, beta in {0.5, 1, 2} (selected on
  dev). Detection: TKNN (k-th similarity to the target known-memory), DIS (-JS divergence between branches), and their
  ZRUN combinations with ZRUN_E. All settings above are fixed before the run; no other values are tried.
- **Selection rule:** same as D1 (>= +0.30 dev H over D1, ACC not lower). **Attribution:** E5 is also run on DOCO + cand;
  a post-hoc graph that helps DOCO equally is a module, not a VRDD effect, and is reported as such. If a graph signal
  passes, its pseudo-labels become the E3 teacher (graph inside adaptation) in a separate amendment.

## Amendment D3a (2026-11-21, after an external critique of D3, before any E5 result was read)
The E5 graph logic of D3 is unchanged (GRAPH, TKNN, DIS identical); the script only adds audits and simple baselines.
- **Baselines added:** MAJ (unweighted majority vote of the K neighbours' hard pseudo-labels) and PROTO (cosine to
  per-class prototypes of memory features by hard pseudo-label, T3A-style; also as an OOD score), with the same beta grid.
- **Diagnostic ceiling:** ORACLE = same neighbours, TRUE labels (audit only, never a method).
- **Audits (true labels used only here):** both-wrong rescue rate and LOGP-correct harm rate per classifier; neighbour
  true-class purity (feature geometry) vs neighbour pseudo-label accuracy (label contamination), on all known and on
  both-wrong queries; memory unknown fraction and memory pseudo-label accuracy; fraction of unknown neighbours for
  known vs unknown queries (unknown clustering); DIS failure modes (unknowns where branches agree, knowns where they
  disagree); per-domain dACC of GRAPH vs LOGP.
- **Decision rule (all must hold for GRAPH to proceed):** (1) dev H >= D1 + 0.30 with ACC not lower; (2) GRAPH beats the
  best of MAJ and PROTO (each at its own best beta) by >= +0.30 dev H, otherwise the simpler baseline is the candidate
  instead; (3) both-wrong rescue minus LOGP-correct harm is positive on both dev streams; (4) no dev domain with dACC
  < -1.0. Detection signals (TKNN, PROTO, DIS) follow rule (1) on AUROC/H.
- **Not allowed from E5 alone:** using the graph as the E3 teacher. That needs a separate amendment, and only if the audit
  shows the gain comes from geometry (purity on both-wrong queries clearly above neighbour pseudo-label accuracy ->
  label contamination is the limiter) and not from propagating the branches' own errors.
- **Interpretation of ORACLE:** ORACLE minus GRAPH = loss caused by pseudo-label contamination; ORACLE minus LOGP = what
  the geometry alone could offer. Configuration is frozen before any test stream.

## Result note E5 (2026-11-21, 5080 seed 1, dev; DB1_E5_REPORT.txt, commit 144ad1b on setup-5080)
REJECTED under D3a. GRAPH best (beta 0.5) dev H 72.39 vs D1 73.76 (-1.37), ACC 68.19 vs 70.63; GRAPH beta 1 lowers ACC on
30/30 dev domains; rescue (8.1%) barely above harm (7.3%) at beta 0.5 and below it at larger beta. MAJ and PROTO are worse
or equal. Detection: TKNN AUROC 39.8 (inverted: unknown queries find 57.6% unknown neighbours, memory 26.2% unknown),
PROTO 61.1, DIS 67.2; every ZRUN_E combination lowers H. Audit: neighbour true-class purity 16.4% (both-wrong 6.3%) while
neighbour pseudo-label accuracy is 76.7% -> the limiter is feature geometry, not label contamination; ORACLE (true labels)
also lowers ACC (61.35 at beta 0.5). Known design limitation: M = 4096 for 1000 classes holds about 4 entries per class,
so K = 10 neighbours necessarily cross classes; this was fixed in D3 before the run and is recorded, not re-tuned.
DOCO + cand behaves identically, so none of it is VRDD-specific. Conclusion: post-hoc use of the frozen DINOv2 branch
(fusion E1, weighting A/B, source kNN E4, target graph E5) is exhausted at about +0.2 over DOCO + cand; only adaptation
(E3, E2) remains.

## Amendment D4 (2026-11-21, after E3 + audit R, before any E6 run)
Stage E6 (CPU, `db1_e6_tsr.py`, design in DESIGN_FAST_SLOW_DRAFT.md, candidate K1 CN-TSR). Fixed before the run: top-k = 5
of the LOGP fusion; tau = 0.05; source prototypes = mean of the D2 bank (10 clean ImageNet-train images / class); moment
correction RAW / CEN / WHT with per-dimension EMA 0.9 over batches, updated with the current batch's D1-known samples
(z > 0, no labels) before prediction; beta in {0.5, 1, 2}. Detection: CC = max prototype cosine within the top-5, SKNN =
10th cosine to the bank on normalised features, each combined with ZRUN_E by causal running z.
**GO (all required, dev, VRDD + DINO):** the best TSR configuration (norm x beta, selected on dev) reaches >= +1.0 ACC and
>= +1.0 H over D1 (LOGP + ZRUN_E: 70.63 / 73.76), ACC gain positive on both dev streams, no dev domain with dACC < -1.0.
Detection variants follow the same H rule. **Attribution:** the same configuration on DOCO + DINO is reported; a gain
that DOCO + DINO shares equally makes CN-TSR a module, claimed as such. **NO-GO:** the dual-backbone line stops as a
main-method route; E3C (proposed in E3R_RESULT.md, never approved) is withdrawn. A GO does not authorise K2 or any GPU run.

## Result note E6 (2026-11-21, 5080 seed 1, dev; DB1_E6_REPORT.txt, setup-5080 2184f33; script identical to main fa1d9d8)
**D4 decision: NO-GO.** Best configuration (WHT, beta 0.5, ZRUN_E_CC): ACC 70.37 vs D1 70.63 (-0.26), H 73.63 vs 73.76 (-0.13);
negative on both streams. DOCO + DINO with the identical configuration: -0.23 / -0.01 (VRDD - DOCO with CN-TSR +0.14 / +0.24).
Exploratory: inside the top-5 (truth present) the source-prototype choice is right 68.4% vs LOGP 79.1%; it is better only on
both-wrong samples (25.4% vs 10.0%), too few to compensate. NCM 1000-way 57.5-58.3% < DINO linear head 62.2%: in this form the
CLS features carry no class information that the head misses. Moment correction helps slightly (NCM +0.8, CC AUROC +0.2), the
strictly-prior variant equals batch-online (68.4 / 68.4), EMA updates carry 26.6% unknowns (SSB-Hard 35.9%). Prototype noise:
5 vs 10 images/class costs about 1.4 pp, far below the 10.7 pp gap to LOGP. Bank self-NCM 90.27% confirms index alignment.
Per D4: CN-TSR stops; the dual-backbone line stops as a main-method route; E3C is withdrawn. This concerns the tested variants
(frozen CLS features, 10-image prototypes, top-5, post-hoc and CE distillation), not feature-level fusion in general.
