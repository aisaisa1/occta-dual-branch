# Strong-method research log (Places365 DEV first)

Target (research goal, not a gate): +4 pp each in ACC, AUROC, H over DOCO+P1 (Places A0: ACC 65.95, AUROC 79.92, H 72.16).
Labels are used only for metrics and explicitly marked oracle diagnostics.

## D. Diagnosis (2026-11-16, CPU, existing outputs; scripts in diag/)

| # | Check | Result | Reading |
|---|---|---|---|
| D0 | Per-domain A0, entropy vs energy/MSP/MLS AUROC; arm H; oracle best-arm per domain | Energy AUROC 80.94 (+1.02 vs entropy). Oracle best of {A0, ADD, ADD_RAND, ADD_K, ALL, DROP} per domain: H 73.22 (+1.06). ALL loses ACC in **every** domain, incl. brightness (80.4 → 80.1); its H wins on brightness/snow/frost come only from AUROC | Domain-adaptive expansion over tested sizes is capped near +1 pp H. ALL "wins" are AUROC-driven |
| D1 | AUROC of geometric support s(x) and fusion with entropy (ADD outputs) | s(x) 72.6 vs entropy 82.3; best fusion 82.3 | Prompt-free kNN geometry is not a usable OOD score here |
| D2 | Closed-form feature moment correction before the head (f = pinv(W)(logits−b), exact to 7e-8), causal EMA stats | all-sample stats + scale: ACC +0.10, AUROC +1.14, H +0.53, 15/15 domains | DOCO already aligns moments; residual global correction moves ACC ≈ 0 |
| D3 | T3A prototype classifier (continual) | ACC +0.72, AUROC −4.75 | Post-hoc classifier refinement moves ACC < 1 pp |
| Prior | UB-E2 oracle-CE update (blur), RBD, E0034, KR | oracle labels in update: +1.4 H; halving the step: no gain; ADD-K: +0.12 | Selection/labels inside the current update structure are capped ~+1.4 |
| Code | doco.py | AdamW re-created each batch ⇒ constant-norm sign step 7.84 (prompt init norm 2.8); EMA α=0.999 on the new prompt (no smoothing); only final-layer CLS moments aligned, source stats from 300 images (mean differs 36% rel. from a 1,865-image estimate) | Update capacity/SNR is the untested bottleneck |

**Falsifiable diagnosis:** the ACC ceiling is set by the update rule and the alignment target (one noisy final-layer moment
target, residual-blind sign steps), not by which samples are admitted. If PO or ML does not raise ACC by ≥ 0.55 pp, this is falsified.

## L. Literature used (abstract-level unless noted; verify before citing)
- DOCO, Yang et al., CVPR 2026 (arXiv 2604.21772): only OCTTA method; baselines Tent, CoTTA, EATA, DPCore, STAMP, UniEnt, COME.
- FOA, Niu et al., ICML 2024 "Test-Time Model Adaptation with Only Forward Passes": per-layer CLS mean/std discrepancy to source + activation shifting; DOCO's PromptViT already contains FOA's `layers_cls_features` helpers.
- signSGD (Bernstein 2018); Balles & Hennig 2018: first Adam step = sign descent.
- T3A, Iwasawa & Matsuo, NeurIPS 2021 (D3).
- LU-OSTTA, Rafi et al., WACV 2026; Li 2026 "A Closer Look at InD vs OOD Accuracy for OSTTA" (arXiv 2606.01973); UniEnt CVPR 2024.

## C. Candidate methods (formulated before SM-1)

**C1 PO: SNR-aware persistent optimisation.** Keep AdamW moments across batches:
m_t = β1 m_{t−1} + (1−β1) g_t, v_t = β2 v_{t−1} + (1−β2) g_t², Δp = −η m̂_t/(√v̂_t+ε) − ηλp.
With noisy signs (agreement q), E|m̂|/√v̂ ≈ |2q−1| for consistent coordinates and ≈ 0 for noise, so the step shrinks on
noise and stays full on signal; DOCO's fresh optimizer gives |Δp_j| = η for every coordinate. Problem addressed:
residual-blind sign walk (prompt norm drifts to ~150, gains not retained). Expected: ACC↑ (less drift), AUROC ±.
Cost: zero. Risk: bootstrap-dominated v̂ shrinks steps (observed step 1.2 vs 7.8) ⇒ may behave like a small lr,
which E0034 found unhelpful; a step-norm-matched control is required if PO wins.

**C2 ML: multi-layer moment alignment.** L_stat = (1/12) Σ_l ||σ_l(p) − σ_s,l|| + ||μ_l(p) − μ_s,l||.
Problem addressed: final-layer moments are 1,536 constraints on 6,144 prompt dims; corruption shifts arise in early
blocks. Expected: ACC↑ (FOA evidence), AUROC ↑ if unknowns stay distinct. Cost: none extra (same forward).
Risk: per-layer source stats from different images than DOCO's; layer weights fixed equal (FOA convention).

**C3 DD: decoupled detection path.** Two prompts: p_c updated on the admitted set (classification), p_d updated on
all 64 images (detection). Output: ŷ = argmax f(x; p_c), score = −H(f(x; p_d)). Problem addressed: KR inverted-U,
adding unknowns raises AUROC (+3.0 for ALL) but costs ACC (−2.1). Expected from existing arms: ACC ≈ A0/PO/ML,
AUROC ≈ ALL ⇒ H ≈ +1.3 on top of the classification gains. Cost: 2× forward/backward.
Risk: two-path output must be reported as such; novelty vs LU-OSTTA/UniEnt to be argued.

**C4 US: unknown-separation objective** (UniEnt-style entropy maximisation on confidently rejected samples).
Lower priority: ORACLE-ID entropy minimisation was −11 AUROC; sign steps amplify any objective; risk of pushing hard knowns.

**C5 Reliability-weighted / domain-adaptive admission (hypotheses A/B).** Deprioritised: purity irrelevant (ADD-K < ADD_RAND),
oracle best-arm per domain +1.06 H.

Selection: C1 and C2 first (cheap, address the diagnosed bottleneck, independent), then C3 on the best of them.

## Timeline (measured throughput: 270–300 s per Places domain, ≈ 70–75 min per 15-domain arm)
| Milestone | Content | GPU h | Date |
|---|---|---|---|
| SM-1 | PO, ML, PO_ML on Places | ~4 | 2026-11-16/17 |
| SM-2 | DD (+ controls: step-matched for PO if it wins) on the best SM-1 arm | ~3–5 | 2026-11-17/18 |
| SM-3 | Ablations of the selected method; seeds 2–3 on Places | ~6–9 | by 2026-11-21 |
| SM-4 | 5 other OOD streams × selected method (+A0 exists) | ~6–12 | by 2026-11-25 |
| SM-5 | seeds on all streams, write-up | ~15–25 | by 2026-11-30 |

## Run log
- 2026-11-16 src_stats.py: 1,865/2,000 images kept; layer-12 vs DOCO train_info: mean rel. diff 0.36, std 0.047. GPU 44 s.
- 2026-11-16 smoke (10 batches, domain 0): all four arms PASS (batch-0 parity, bootstrap 50 calls, refine 1 call). PO live
  step ≈ 1.2 vs native 7.8. ML forward bitwise equal to native forward_features (test_ml_equiv.py).
- 2026-11-16 SM-1 started (pipeline.sh: PO → ML → PO_ML).
- 2026-11-16 23:02 **PO complete (15/15): ACC 65.71 (−0.24), AUROC 78.65 (−1.28), H 71.50 (−0.66), 2/15 domains. H-PO NOT SUPPORTED.**
  The SNR-weighted step (≈1.2 vs 7.8) lowers AUROC in 13/15 domains; consistent with E0034 (smaller steps do not help).
- 2026-11-16 ML partial (6/15): AUROC +2.85..+2.98 but ACC −3.5 (blur −6). Multi-layer alignment hurts classification, helps detection.
- 2026-11-16 **D5/D6 (exact CPU recombination of independent paths):** probability ensembles of independently adapted
  trajectories raise ACC although members are individually worse: A0+PO ACC +0.72 (14/15 domains, full stream);
  A0+PO+ML (6 domains) ACC +1.00, AUROC +3.40 (energy of mean logit), H +1.90. Mechanism hypothesis (C6, new):
  DOCO's constant-norm sign walk makes each trajectory a high-variance estimator (I0026: 1–2 pp swings); averaging
  K decorrelated trajectories reduces that variance, and detection benefits from an unknown-exposed/ML member.
- Amendment SM2-A1 (2026-11-16, before any SM-2 outcome): A0_ALL runs the full 15 domains (not only 0–1) so it can serve
  as an ensemble member with saved logits; domains 0–1 still serve as the KR-ALL reproduction check.
- 2026-11-17 prior-art search for C6 (queries: "test-time adaptation ensemble of multiple adapted models trajectories variance
  reduction continual"; "multiple prompts ensemble test-time adaptation ViT open-set OOD 2025"; search-snippet level only):
  weight averaging with the source model (ROID, survey IJCV 2024; IJCAI 2024 symbiosis); self-ensemble of intermediate
  classifiers for variance reduction (Neurocomputing 2025); NeurIPS 2024 non-stationary TTA notes one-step adaptation has
  high variance and averages historical models; prompt ensembles in CLIP TTA (ETTA, Gao et al. 2408.16486). No hit for an
  ensemble of independently adapted trajectories in OCTTA, nor for heterogeneous-objective members with a detection member.
  Novelty must be argued as variance analysis of DOCO's sign walk + decoupled detection, not as "ensembling".
- 2026-11-17 00:09 **ML complete: ACC 62.78 (−3.17), AUROC 80.53 (+0.60), H 70.29 (−1.87), 3/15. H-ML NOT SUPPORTED** (AUROC gain
  shrank from +2.9 early to +0.6; fog −3.7 AUROC). Full-stream ensembles (D6): A0+PO+ML energy ACC 66.96 (+1.01),
  AUROC 82.39 (+2.47), H 73.75 (+1.58); vs the fair A0-energy control (H 72.55) the ensemble adds +1.20 H.
- Amendment SM1-A1 (2026-11-17 00:32): PO_ML stopped after 5/15 domains for futility (ACC −5.02, H −3.94, 0/5; adds nothing as
  a 4th ensemble member on those domains). Partial domain 05 archived as PO_ML_stopped_05. SM-2 queue released.
- 2026-11-17 00:55 SS partial (5/15): ACC +0.88, AUROC +1.08, H +0.97, 4/5 domains: first single change raising all three.
  Supports "noisy alignment target" (DOCO's 300-image source mean differs 36% rel. from a 1,865-image estimate).
- Amendment SM3-A1 (2026-11-17, before any SS10 outcome): queue = src_stats n=10/class (10,000 drawn) -> SS10 (run_sm3.py,
  identical to SS except the source file) -> A0 seeds 2, 3. Dose-response prediction (frozen now): if target noise is the
  mechanism, SS10 >= SS on H (macro) and on ACC.
- 2026-11-17 01:39 **SS complete: ACC 66.48 (+0.53), AUROC 80.29 (+0.36), H 72.62 (+0.46), 10/15 -> INCONCLUSIVE (below tau 0.55);**
  strong early (+0.97 H after 5 domains), fading late.
- 2026-11-17 02:55 A0_ALL complete; reproduces KR-ALL exactly (domain 0 bitwise; full-stream entropy AUROC 82.92 = KR). With
  saved logits, A0_ALL energy AUROC 84.49.
- **D7 decoupled ensemble (15 domains, exact CPU; best of all P x S subsets = DEV selection):** prediction = mean prob of
  A0+PO+ML+SS, score = energy of A0_ALL -> ACC 67.35 (+1.41), AUROC 84.49 (+4.57), H 74.86 (+2.70 vs entropy A0; +2.31 vs
  energy A0). 5x adaptation compute. ACC remains the bottleneck.
- 2026-11-17 04:05 **SS10 complete: ACC 66.12 (+0.17), AUROC 80.32 (+0.40), H 72.42 (+0.26), 8/15. Frozen dose-response
  prediction (SS10 >= SS) FAILED** -> target noise is not the main mechanism; SS's +0.46 is small and saturating.
  Source-stat rel. mean error vs the 9,278-image estimate: DOCO 300 imgs 34.6%, SS 1,865 imgs 11.1%.
- D8 ceilings: any-member-correct oracle 74.0 (A0/PO/ML/SS), 74.9 with ALL; mean-prob ensemble 67.35; member agreement 0.80.
- D7 with SS10 as 5th prediction member: ACC 67.67 (+1.72), AUROC 84.49 (+4.57), H 75.06 (+2.90 vs entropy A0).
  Each added member ~+0.3 ACC, diminishing.
- 2026-11-17 06:19 DOCO+P1 seeds 2, 3 complete. **Baseline (entropy, 3 seeds): ACC 65.51 ± 0.39, AUROC 80.37 ± 0.78, H 72.06 ± 0.33.**
  Any earlier single-seed claim < ~0.5 H (incl. GEO-ADD +0.46 Places, SS +0.46) is within seed noise.
- K=2 seed ensemble (A0+s2) ACC 66.68 = heterogeneous A0+PO 66.67 -> mechanism = trajectory-variance reduction.
- **VRDD method-seed 1 (PROTOCOL_SM4, K=3 seeds 1-3 + A0_ALL energy): ACC 67.05 (+1.54 vs baseline mean), AUROC 84.49 (+4.12),
  H 74.67 (+2.61).** Ablations: no detection path H 73.78 (+1.72); entropy score H 74.06 (+2.00). K curve ACC: 65.95 -> 66.68 -> 67.05.
- SM-4 Places queue started (A0_ALL seeds 2,3; A0 seeds 4-9). Harness v4 (run_sm4.py, --stream) ready for held-out streams.
- 2026-11-17 08:20 **Recovery.** Planned power-off at 06:51 (Windows event 1074, Start menu) interrupted A0_ALL seed2 at domain 5.
  Domains 0-4 COMPLETE, outputs/boundary hashes verified; partial domain 5 archived to E:/DOCO_SM/runs/_interrupted_20261117
  (not used). Code backed up to E:/DOCO_SM/code_backup_20261117. run_sm4 smoke on textures: A0 parity bitwise PASS; seed path PASS.
  Amendment SM4-A1: queue resumed with pipeline5.sh (skips COMPLETE domains); held-out VRDD seed-1 moved before Places seeds 7-9.
- 2026-11-17 audit (D11, CPU): VRDD-s1 vs A0 per domain: dACC +0.36..+1.88 (15/15 positive), dAUROC +2.1..+5.8 (15/15).
  Continual trend: dACC slope -0.05 pp/domain, dAUROC +0.06 pp/domain (no collapse; ACC gain largest in early/blur domains).
  No start-of-domain transient (ACC first vs last third of each domain ~equal).
  **ACC bottleneck = routing-rejected knowns:** 33.5% of knowns, ensemble ACC 38.5% (top-5 69.9%, any-member 48.6%, mean conf 0.32)
  vs admitted knowns 81.6% (top-5 95.7%). +12 pp on rejected knowns = +4 pp overall ACC.
- T3A head on the K=3 ensemble features (prediction only): M=50 +0.75, 100 +0.86, 200 +0.83, 500 +0.80, no filter +0.79 ACC
  (plateau; AUROC untouched because the score comes from A0_ALL).
- Detection side: z-fusion of A0_ALL with classification-ensemble energy: no gain (84.25-84.56 vs 84.49);
  detection ensemble A0_ALL s1+s2 (7 domains): +0.45 AUROC.
- 2026-11-17 external-review audit -> PROTOCOL_SM5.md (accepted/rejected with reasons). CPU checks (diag/d12, d13):
  fair baseline = mean of 3 DOCO seeds; K=1 decoupling alone H +1.61 (ACC 0, AUROC +4.12); 3-seed ensemble alone H +1.72;
  VRDD H +2.61. ACC gain located entirely on the 26% knowns with member disagreement (error -6.2 pp at 1/3 disagreement,
  -4.3 pp at 2/3); Brier ambiguity decomposition: 0.4662 = 0.4509 + 0.0153 diversity.
  Detection mechanism: in A0_ALL unknown feature norm shrinks 32.0 -> 28.6 (known 31.5 -> 30.9); energy d' 1.26 -> 1.49;
  unknowns' mean gap to source 6.9 -> 5.1.
- Amendment SM4-A2: pipeline6 inserts A0X (EMA iterate averaging d in {0.5,0.9,0.97} + flip TTA, pure inference on the native
  trajectory) and PO_LR (persistent AdamW, lr x 6.5) before the remaining SM-4 queue; pipeline5 loop stopped at ALLS2 domain 8
  (domain process left to finish).
- 2026-11-17 11:02 **A0X complete (15/15, bitwise A0 trajectory).** Single-trajectory variants, dACC vs DOCO seed 1:
  EMA d=0.5 +0.02, d=0.9 -0.34, d=0.97 -1.27 -> **iterate averaging REJECTED** (consecutive prompts too correlated; averages stale
  prompts). Flip TTA +0.32 (consistent). VRDD K3 + flip of seed 1 as 4th member: ACC 67.22 (+1.71 vs 3-seed mean), H 74.77 (+2.71).
- 2026-11-17 11:03 PO_LR BLOCKED at batch-0 parity (engineering, F-SM-1): lr x 6.5 was also applied to the 50-step stream
  bootstrap, which the protocol keeps native. Fixed in run_sm5.py (scale only when an adapted prompt exists); blocked run
  archived to _interrupted_20261117/PO_LR_blocked_bootstrap_lr; no outcome was observed beyond batch 0.
- 2026-11-17 11:50 PO_LR partial (10/15): ACC +1.52, AUROC -0.02, H +0.92, 9/10 domains; single PO_LR path ACC 64.74 > K=3 DOCO
  seed ensemble 64.48 (10 domains). PO's failure was step shrinkage, not SNR weighting. **Amendment SM5-A1 (adaptive, declared):**
  queue reprioritised to PO_LR_ALL (detection path with PO_LR) and PO_LR seeds 2, 3 before the remaining SM-4 queue. Any PO_LR-based
  VRDD claim requires the held-out streams (decision on which variant runs there taken after the Places PO_LR runs).
- 2026-11-17 12:10 **PO_LR complete (15/15): ACC 67.15 (+1.20 vs seed 1; +1.64 vs 3-seed mean), AUROC 79.41 (-0.51), H 72.67 (+0.51), 10/15.**
  Decoupled with A0_ALL (2x compute): ACC +1.64, AUROC +4.12, H 74.74 (+2.68) >= VRDD K3 DOCO (4x, H 74.67).
  K3 DOCO + PO_LR + A0_ALL (5x): ACC 67.75 (+2.24), H 75.12 (+3.06); + flip(seed1): H 75.13.
  Interpretation: persistent Adam moments average gradient noise across batches inside one trajectory (variance reduction at 1x);
  its own AUROC loss is irrelevant once detection is decoupled.
- 2026-11-17 13:2x SM-6 (own mechanism candidate): mixture-weighted moment alignment for the detection path (PROTOCOL_SM6.md,
  run_sm6.py arms POMW_ALL, MW_ALL), queued after PO_LR seeds 2-3 via pipeline8.sh.
- 2026-11-17 13:27 **PO_LR_ALL complete: energy AUROC 86.64 vs A0_ALL 84.49, better in 15/15 domains.** PO_LR + PO_LR_ALL (2x compute):
  ACC 67.15 (+1.64), AUROC 86.64 (+6.27), H 75.55 (+3.49) vs 3-seed DOCO mean. K3 DOCO + PO_LR (pred) + PO_LR_ALL: H 75.93 (+3.87).
- Self-ensemble plan (Li et al., Neurocomputing 2025, internal linear heads on intermediate features; untested on transformers):
  se_extract.py (source per-layer CLS, 30+10 img/class) queued after PO_LR seed 2 (pipeline9). Heads trained on source only;
  layer selection by a source-validation rule fixed before any target evaluation.
- 2026-11-17 14:35 **PO_LR seed 2 complete: ACC 66.78 (+1.57 vs DOCO seed 2), AUROC 80.16 (+0.23), H 72.74 (+1.05), ACC positive 10/15.**
  PO_LR ACC gain replicates over 2 seeds (+1.20, +1.57); gain grows along the stream (seed 2: early domains ~0, later +2.5..+5.2).
- 2026-11-17 14:43 SE source features extracted (30k train / 10k val, final head 91.9%). Internal heads source-val top1:
  L1 1.3, L2 5.1, L3 7.4, L4 12.1, L5 14.8, L6 23.4, L7 30.1, L8 41.5, L9 57.7, L10 74.0, L11 86.5 (final 91.9).
  Frozen greedy rule selected S = {3, 4, 12}, source-val gain only +0.06 pp (likely weak; all 11 heads logged for ablation).
  POLRSE queued after PO_LR seed 3 (pipeline10).
- 2026-11-17 15:50 **PO_LR 3 seeds complete (paired vs DOCO same seed): dACC +1.22 +- 0.35 (+1.20, +1.57, +0.88; ACC positive
  13/15, 10/15, 11/15), dAUROC -0.68 +- 1.01, dH +0.46 +- 0.61.** ACC gain robust across seeds; own-path AUROC not improved, which is
  irrelevant for the classification path of VRDD (detection decoupled). PO_LR = confirmed classification-path component.
- 2026-11-17 15:50 **PO_LR 3 seeds complete.** DOCO ACC 65.50±0.39 AUC 80.37±0.78 H 72.06±0.33; PO_LR ACC 66.72±0.46 AUC 79.69±0.41
  H 72.52±0.32; paired diff ACC +1.22±0.35 (all 3 seeds positive: +1.20, +1.57, +0.88), AUROC -0.68±1.01, H +0.46±0.61.
  PO_LR seed-ensemble + PO_LR_ALL (seed 1) energy: K1 ACC +1.65 AUC +6.26 H +3.48 (2x); K2 H +3.83 (3x); **K3 ACC 67.92 (+2.41),
  AUROC 86.64 (+6.26), H 76.05 (+3.98) (4x)** vs 3-seed DOCO mean. Detection path still single-seed.
- 2026-11-17 16:15 **Amendment SM7-A1: POLRSE stopped after 4/15 domains for futility.** Trajectory = PO_LR seed 1 (pred equal).
  Self-ensemble with frozen rule S={3,4}: ACC -2.06; every subset negative ({11}: -1.22; {9,10,11}: -1.71; {6..11}: -1.92).
  Internal heads collapse on severity-5 corruptions (L1-L5 0.1-0.5% top-1; L11 ~55% vs final 62%) and read prompted mid-layer
  features that differ from the prompt-free source features they were trained on. **SE REJECTED** for ViT-B/16 1000-class OCTTA.
- 2026-11-17 17:10 **Amendment SM6-A1: POMW_ALL stopped after 10/15 domains; MW_ALL skipped.** Weighted-moment detection path
  AUROC 84.97 vs uniform PO_LR_ALL 85.39 (-0.42), wins 3/10; frozen pass rule (>=10/15) unreachable. **MW mechanism claim DROPPED**;
  detection path keeps uniform (all-sample) moments. Interpretation: routing-score weights d(x) are too flat to change the moment
  estimate meaningfully; the uniform all-sample alignment already contracts unknown features.
- 2026-11-17 17:12 **Amendment SM5-A2:** held-out validation switched to the current best configuration VRDD-PO
  (classification PO_LR, detection PO_LR_ALL; energy score), chosen on Places before any held-out run. Queue (pipeline13):
  Places PO_LR_ALL seeds 2,3; then per held-out stream PO_LR s1 + PO_LR_ALL s1; then PO_LR s2, s3. DOCO-based remaining runs
  (ALLS3, A0 seeds 4-9) deprioritised. DOCO+P1 seed 1 reference exists for all six streams (P1 cache).
- 2026-11-17 19:47 **Places 3-seed VRDD-PO (paired method seed s = PO_LR seed s + PO_LR_ALL seed s, energy):**
  DOCO ACC 65.51±0.39 AUC 80.37±0.78 H 72.06±0.33; **VRDD-PO K1 (2x) ACC 66.72±0.46 AUC 86.40±0.26 H 75.18±0.33**;
  paired diffs ACC +1.21, AUROC +6.03, H +3.12 (per seed +3.38, +3.40, +2.56). K3 (4x, shared 3 classification seeds):
  ACC 67.92, H 75.96 (+3.90). Held-out validation started (pipeline13).
- 2026-11-17 22:10 **Held-out #1 Textures (seed 1), VRDD-PO K1:** ACC 65.86 (+0.50), AUROC 87.85 (+5.35), H 75.18 (+2.33), H positive
  14/15 domains; vs DOCO-energy control (H 73.77) +1.41. Generalises from the Places development stream.
- 2026-11-18 00:34 **Held-out #2 iNaturalist (seed 1), VRDD-PO K1:** ACC 66.46 (+1.04), AUROC 98.66 (+2.25; DOCO already 96.40),
  H 79.24 (+1.50), H positive 14/15; vs DOCO-energy (H 77.99) +1.25.
- 2026-11-18 02:57 **Held-out #3 SUN (seed 1), VRDD-PO K1:** ACC 66.51 (+1.16), AUROC 95.95 (+5.40), H 78.40 (+2.66), H positive
  **15/15**; vs DOCO-energy (H 76.54) +1.86.
- 2026-11-18 05:21 **Held-out #4 SSB-Hard (near-OOD, seed 1), VRDD-PO K1:** ACC 66.62 (+0.83), AUROC 65.42 (-0.36), H 65.94 (+0.20),
  H positive 7/15; DOCO-energy H 65.93. **Detection path gives no AUROC gain on near-OOD** (as anticipated in PROTOCOL/Bab 3):
  semantically close unknowns are not pushed away by source-statistics alignment. ACC gain from PO_LR persists.
- 2026-11-18 07:50 **Held-out #5 NINCO (seed 1), VRDD-PO K1:** ACC 66.64 (+1.11), AUROC 81.47 (+1.92), H 73.23 (+1.45), H positive
  13/15; DOCO-energy H 71.77 (energy alone gives no gain here; +1.46 comes from the method). Held-out seed-1 sweep complete
  (5/5 streams H positive on average; ACC +0.50..+1.16; AUROC gain large on far-OOD, small on NINCO, none on SSB-Hard).
  Pipeline13 continues with PO_LR seeds 2,3 on held-out streams.
- 2026-11-18 10:07 **Held-out Textures PO_LR seeds 1-3 complete:** ACC 65.87 / 66.02 / 66.49 (mean 66.13). DOCO held-out reference
  exists only for seed 1 (65.36); DOCO seeds 2-3 held-out still to run before a paired 3-seed delta can be reported.
- 2026-11-18 12:35 **Held-out iNaturalist PO_LR seeds 1-3 complete:** ACC 66.47 / 65.98 / 66.84 (mean 66.43); DOCO seed-1 reference 65.42.
- 2026-11-18 14:53 **Held-out SUN PO_LR seeds 1-3 complete:** ACC 66.51 / 65.96 / 66.49 (mean 66.32); DOCO seed-1 reference 65.35.
- 2026-11-18 17:13 **Held-out SSB-Hard PO_LR seeds 1-3 complete:** ACC 66.62 / 66.70 / 66.48 (mean 66.60); DOCO seed-1 reference 65.79. NINCO s2/s3 next.
- 2026-11-18 19:32 **Held-out NINCO PO_LR seeds 1-3 complete:** ACC 66.64 / 66.45 / 66.25 (mean 66.45); DOCO seed-1 reference 65.53. **Pipeline13 DONE.** PO_LR 3 seeds complete on all 5 held-out streams. GPU idle; next queue awaits user approval.
- 2026-11-19 **Amendment SM5-A3 (user-approved continuation, before any new outcome):** pipeline14 = held-out DOCO (A0) seeds 2,3
  (paired 3-seed baseline) -> held-out PO_LR_ALL seeds 2,3 (3-seed detection path) -> DOCO seed 4 on Places + held-out
  (C1 = average of K+1 DOCO paths, compute-matched to VRDD K=3). Harness run_sm5.py unchanged. C3 (persistent SGD-momentum)
  and LAION-C require new code: protocols frozen and smoke-tested before they are queued (pipeline15).
- 2026-11-19 **Amendment SM5-A4 (user-approved):** C3 control frozen in PROTOCOL_SM8.md (persistent SGD-momentum, step norm
  calibrated once to DOCO's 7.84 via a 20-batch smoke); harness run_sm8.py = run_sm5.py + PS_LR (+ env-configurable P1 root).
  LAION-C support frozen in laion_c/PROTOCOL_LAION.md (in-memory constant rebinding; preflight PASS 6/6 streams, 4,992+4,992 per
  domain). pipeline15 queued to start after DONE14: SM8 calibration + PS_LR seeds 1-3 (Places) -> LAION P1 cache (DOCO seed 1)
  -> LAION harness parity smoke -> LAION PO_LR/PO_LR_ALL seed 1 -> DOCO seeds 2,3 -> PO_LR, PO_LR_ALL seeds 2,3.
- 2026-11-19 Backbone check (CPU): no offline backbone stronger than ViT-B/16 augreg2 (DINOv2 branch earlier: DOCO-DINOv2 ACC 55.7,
  H 64.6, far below). Stronger candidates require download + new P1 caches; deferred. **Amendment SM5-A5:** PROTOCOL_SM9.md
  (stochastic depth on refine updates only, p_max 0.1 / 0.2, arms PO_LR_DP10/20 in run_sm8.py) inserted at the start of
  pipeline15 (Places seed-1 screen), before C3 and LAION-C. pipeline15 restarted before it had started any GPU work.
- 2026-11-20 07:10 **Held-out 3-seed paired (d19; DOCO seeds 1-3 entropy vs VRDD-PO K1 = PO_LR s + PO_LR_ALL s, energy):**
  Textures dACC +0.50 dAUC +4.75 dH +2.12 (H+ 42/45); iNaturalist +1.25/+2.70/+1.78 (42/45); SUN +1.30/+6.05/+2.97 (45/45);
  SSB-Hard +1.43/+0.67/+1.01 (34/45; seed-1 AUROC loss not replicated: dH per seed 0.20, 1.19, 1.65); NINCO +1.38/+1.79/+1.57 (43/45).
  K3 dH: +2.72, +2.68, +3.89, +1.50, +2.24. Wilcoxon over 45 domain x seed pairs p < 0.02 for ACC, AUROC, H on every stream
  (domains within a stream are sequential; per-seed deltas reported alongside). Output logs/heldout_3seed.json.
- 2026-11-20 08:05 **C1 compute-matched control, Places (d20):** C1 2x (mean of 6 two-seed DOCO ensembles, best of entropy/energy
  score) ACC 66.66 AUROC 81.81 H 73.46 (sd 0.20) vs VRDD K1 (2x) 66.72/86.40/75.18 -> dH +1.72, dACC +0.06.
  C1 4x (DOCO seeds 1-4) 67.28/82.14/73.97 vs VRDD K3 (4x) 67.92/86.40/75.96 -> dH +1.99, dACC +0.64.
  Bab 3 criterion 3 (advantage over equal compute) holds on Places; at equal compute the ACC advantage is small (persistent
  optimizer ~ one extra DOCO seed), the H advantage comes from the decoupled detection path. Held-out C1 after A0 seed-4 runs.

- 2026-11-20 C1 held-out textures (d20, best of entropy/energy for C1): C1 2x ACC 66.53 AUROC 86.87 H 75.35 vs VRDD K1 66.12/88.11/75.44 (dH +0.09, dACC -0.41); C1 4x 67.06/87.38/75.89 vs VRDD K3 67.04/88.11/76.04 (dH +0.15, dACC -0.03). On textures, compute-matched DOCO ensembles nearly match VRDD: the H gain over single DOCO (+2.1) is mostly explained by ensembling + energy scoring. Places margin (+1.7/+2.0 H) does NOT transfer to textures. Recorded as negative evidence for criterion 3.
- 2026-11-20 C1 held-out inaturalist: C1 2x 66.22/97.28/78.80 vs VRDD K1 66.43/98.56/79.18 (dH +0.38, dACC +0.21); C1 4x 66.79/97.58/79.30 vs VRDD K3 67.67/98.56/80.07 (dH +0.77, dACC +0.88). Positive but smaller than Places.
