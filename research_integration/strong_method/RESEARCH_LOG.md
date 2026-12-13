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
- 2026-11-20 C1 held-out sun: C1 2x 66.23/92.80/77.29 vs VRDD K1 66.32/95.92/78.25 (dH +0.96, dACC +0.09); C1 4x 66.87/93.02/77.81 vs VRDD K3 67.61/95.92/79.17 (dH +1.36, dACC +0.74).
- 2026-11-20 CIFAR pilot approved by user ('iya boleh'). PROTOCOL_CIFAR_PILOT.md frozen before any outcome (research_integration/cifar_pilot/). Benchmark copied from UniEnt official code: CIFAR-10-C sev5, SVHN-C (UniEnt file), 100 ID + 100 OOD per batch, 15 corruptions continual, energy AUROC. Same ViT-B/16 + linear CIFAR head for every arm. Downloads to E:/DOCO_CIFAR (CPU/network only). GPU stages (runner equivalence gate, head features, pilot) need a GPU slot; pipeline14/15 still queued.
- 2026-11-20 5080 Linux port pushed (6538454): build_p1 (replay of 3060 sample lists through archived runtime), run_sm_linux (in-memory path patches, verify vs 5080 P1 manifest), compare_p1/compare_runs (self-tested on 3060: PASS, bitwise). PROTOCOL_PARITY_5080.md frozen before any 5080 result (stages A P1 tolerance, B harness bitwise self-consistency, C VRDD tolerance).
- 2026-11-20 5080 smoke #1 FAIL (reported by 5080): only source stats differ (torch RNG permutation differs 2.0.1 vs 2.11 in DOCO.obtain_src_stat). Amendment A1: transport 3060 source stats (hash-checked) + reproduce 2 global RNG draws. Tolerances unchanged.
- 2026-11-20 Amendment A2 (PROTOCOL_PARITY_5080): 5080 = independent evaluation environment; cross-machine 0.30 tolerance withdrawn (chaotic adaptation; regenerated PLACES365-C; JPEG decode differs Win/Linux). Gates from 3060 seeds 1-3: DOCO sanity ACC [64.21,66.95], AUROC-e [79.94,83.34]; main dH(K1 vs DOCO-energy) in [1.15,3.99], dACC>0, dAUROC>0. Frozen before any full 5080 run; results reported regardless.
- 2026-11-20 C1 held-out ssb_hard: C1 2x 66.34/66.08/66.21 vs VRDD K1 66.60/66.16/66.29 (dH +0.08, dACC +0.26); C1 4x 66.93/66.23/66.58 vs VRDD K3 67.56/66.16/66.78 (dH +0.20, dACC +0.63). Near-OOD: no AUROC advantage over compute-matched DOCO ensemble.
- 2026-11-20 BUG found by the 5080 (Stage B): run_sm8.py used 'upd' (SM9 DropPath check, line 266) before assignment (line 284) -> NameError for every arm. No run_sm8 run had completed anywhere (pipeline15 not started; pipeline14 uses run_sm5), so no result is affected. Fix: test arm.replace('_ALL','') in DP_MAX. run_sm8 is not in any FREEZE (own_sha only recorded per run).
- 2026-11-20 5080 Stage B: 156/156 bitwise batch gates PASS on domain 0; boundary check failed on torch>=2.6 weights_only default. Amendment A3: TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 in env_5080.sh.
- 2026-11-20 5080 Stage B: boundary RNG mismatch traced by the 5080 to build_p1 replay DataLoader without generator (one global CPU RNG draw per domain). Amendment A4: seeded generator like native _build_loader; rebuild 5080 P1 cache.
- 2026-11-20 **d21 complementarity diagnostic (CPU, existing outputs; diag/d21_complementarity.py, logs/d21_complementarity.json):**
  ID-sample error correlation between the 3 VRDD classification paths (PO_LR s1-3) rho 0.81-0.84 vs 3 DOCO seeds (A0 s2-4) 0.79-0.83;
  disagreement 15-18% vs 17-21%; both-wrong-same-label 69-74% vs 64-70%; ensemble gain over mean single +0.9..+1.3 pp vs DOCO
  +1.2..+1.6 pp; oracle(any of 3 correct) ~72% (ensemble ~67.5%). => VRDD paths are slightly LESS diverse than DOCO seeds; errors are
  mostly shared (bias, not variance). Routing (PO_LR): ID precision of routed set 58-83% (SSB-Hard 58), recall 61-79%; ACC on routed ID
  76-84% vs unrouted ID 28-40% (correlational only). Per-batch ID-ACC noise sd ~7.9 pp for both, ~ binomial sampling noise: no sign of
  extra update instability (EMA iterate averaging already rejected, SM4-A2). ninco DOCO group incomplete (seed4 A0 missing domains).
- 2026-11-20 **d22 attractor/debias check (CPU; diag/d22_attractor_debias.py, logs/d22_attractor_debias.json):** top-10 predicted
  classes take only 5.5-5.9% of ID errors (no attractor-class collapse); causal online marginal debiasing z - tau*log(pi_t)
  (pi_t = EMA of predicted probs over all past samples, label-free) gives +0.03..+0.18 ACC on PO_LR and A0 (Places, Textures, SUN,
  SSB-Hard). Shared wrong labels (d21) are sample-level confusions, not a global prediction bias. **Marginal debiasing REJECTED.**
- 2026-11-20 C1 held-out ninco: C1 2x 66.38/80.58/72.80 vs VRDD K1 66.45/81.43/73.11 (dH +0.31, dACC +0.07); C1 4x 67.01/81.19/73.42 vs VRDD K3 67.55/81.43/73.78 (dH +0.36, dACC +0.54). pipeline14 DONE14 13:38. Summary dH vs C1 (2x/4x): places +1.72/+1.99, sun +0.96/+1.36, inat +0.38/+0.77, ninco +0.31/+0.36, ssb_hard +0.08/+0.20, textures +0.09/+0.15; positive on all 6 streams, mean 2x +0.59.
- 2026-11-20 D21 (CPU, correlational): at equal per-batch admission count, gating the PO_LR adaptation set by detection-path (PO_LR_ALL) energy raises purity vs native routing: places 0.699->0.802, textures 0.709->0.815, inat 0.827->0.949, sun 0.704->0.894, ssb_hard 0.582->0.602, ninco 0.706->0.750; wins 15/15 domains (ssb 14/15). ID recall rises equally. Not causal yet: needs a frozen GPU arm.
- 2026-11-20 PROTOCOL_SM10 frozen (detection-gated adaptation set, arm PO_LR_EG in run_sm10.py = run_sm8 + EG; run_sm8 untouched). CPU unit test: bootstrap native kept, refine admits exactly top-n_b by detection energy of the current batch. Machine: 5080 after A2 gates (paired with 5080 PO_LR/PO_LR_ALL); fallback 3060 after pipeline15. Screen rule: dACC >= +0.30 vs PO_LR seed 1 and >= 9/15 domains.
- 2026-11-20 14:2x pipeline15 bash stopped between domains (python child PODP10 domain left running to completion); replaced by pipeline16 = same queue + CIFAR pilot (features, head, gate, SRC/A0/PO_LR/PO_LR_ALL, report) after SM9, before C3/LAION. CIFAR amendment B1 (32+32 batches) committed before any CIFAR run.
- 2026-11-20 CIFAR pilot moved to the 5080 (user). pipeline16 bash stopped (python child PODP10 d10 left running); pipeline17 = SM9 resume + C3 + LAION (no CIFAR). run_cifar gate now loads the A1 source stats (equal to native on the 3060). Prompt SETUP_5080_CIFAR_PROMPT.md with 3060 reference hashes.
- 2026-11-20 SM9 DP10 (Places seed 1): ACC 64.00 vs PO_LR 67.15 (dACC -3.15, wins 0/15) -> fails PROTOCOL_SM9 rule. DP20 running (expected worse); verdict REJECT pending DP20.
- 2026-11-20 Calibration of SM10 expectation from prior U1 oracle diagnostic (update_utility_u1/U1_REPORT.md): oracle-clean native admission gave ImageNet-C ACC +0.63 only (single model), other oracle variants lower. Admission cleaning ceiling ~+0.6 ACC. PROTOCOL_SM11_DRAFT.md (task-asymmetric capacity: prompts+LN / LoRA in classification path only) written, not frozen.
- 2026-11-20 SM9 VERDICT REJECT: DP10 ACC 64.00 (dACC -3.15, 0/15), DP20 see next line; stochastic depth on refine updates hurts. C3 PS_LR domain 1 BLOCKED: boundary saved SGD optimizer state, resume loads into AdamW (KeyError 'step'). Fix in run_sm8 (fresh native AdamW in boundary; momentum persists via po_state). PS_LR main moved to runs/_blocked; C3 restarts from domain 0 (pipeline17 rerun).
  SM9 DP20: ACC 56.37 (dACC -10.78, 0/15). Both REJECT; more DropPath = monotonically worse.
- 2026-11-20 PROTOCOL_DB0 frozen (dual-backbone stage 0, inference only: ViT-B ref, ViT-L augreg, ViT-L CLIP, ConvNeXt-L, DINOv2-B/L lc on places365+ssb_hard; gates G-CLS source ACC >= VRDD-1.0 both streams; G-DET fused AUROC >= VRDD+1.0 ssb_hard and >= VRDD-0.3 places). 5080 chain runs automatically after SM10 (chain_after_sm10.sh). Prompt SETUP_5080_SM10_DB0_PROMPT.md.
- 2026-11-20 19:21 **SM8 / C3 complete (PS_LR, Places, 3 seeds, 3060).** ACC per seed 63.70 / 63.89 / 65.14, mean **64.24**;
  PO_LR 67.15 / 66.77 / 66.24 (mean 66.72); DOCO 65.95 / 65.21 / 65.36 (mean 65.51). PS_LR <= DOCO + 0.30 ->
  **per PROTOCOL_SM8 the ACC gain of PO_LR is specific to AdamW's per-coordinate normalisation**, not generic to a
  persistent optimizer state (persistent SGD-momentum is even below DOCO, -1.27). VRDD configuration unchanged.
- 2026-11-20 19:21 pipeline17 LAION_P1 FAILED: SSLError CERTIFICATE_VERIFY_FAILED on the timm metadata call to
  huggingface.co (Avast TLS interception); no experiment output affected. Weights are in the local HF cache (offline
  load verified, 86,567,656 params). Restarted the LAION-C part unchanged as pipeline18.sh with HF_HUB_OFFLINE=1.
- 2026-11-20 19:33 pipeline18 LAION_P1 FAILED (code, not environment): pinned shared runtime.py lacks the index adapter
  its TrackingLoader expects. Amendment L1 in PROTOCOL_LAION.md: in-memory re-install of the runtime.py.v2.bak adapter in
  laion_c/patch.py (order-preserving, CPU-tested). Open provenance question logged: the ImageNet-C P1 cache cannot have been
  built by the currently pinned runtime.py (it crashes the same way), so it was built by an indexed version (v1/v2 or a
  later one not kept); P1 sample lists themselves are hash-verified, so cached results are unaffected. pipeline18 restarted.
- 2026-11-20 19:50 LAION_P1 failed again (ent AUC parity 4e-8 > 1e-12). Root cause: laion_c/patch.py used the shared
  runtime.py overwritten on 2026-11-14 instead of the e0028_compat archived runtime. Amendment L1 revised: patch.py now
  calls e0028_compat.install_runtime() (same runtime as all SM harnesses and the ImageNet-C P1 cache build); interim
  adapter removed; failed partial output moved aside. The provenance question above is answered: the cache was built by
  the 6 Nov runtime (archive 8a56efef), kept verbatim in e0028_compat. pipeline18 restarted.
- 2026-11-20 22:25 LAION_P1 complete (36 domains, 9607 s). Places mosaic DOCO+P1 ACC 24.94 / AUROC-energy 67.80.
  LSMOKE BLOCKED before batch 0 (KeyError in geo_add verify: LAION domain names used for ImageNet-C reference paths).
  Amendment L2 in PROTOCOL_LAION.md (verify wrapper in laion_c/sm_patch.py, CPU-checked). pipeline18 restarted (P1 resumes as complete).
- 2026-11-20 22:28 LSMOKE stopped on FileExistsError (output dir of the BLOCKED attempt); moved to E:/DOCO_SM/runs/_blocked/L_smoke_geo_verify_keyerror_20261120, restarted.
- 2026-11-20 22:29 LSMOKE BLOCKED (cached path root E:\DOCO not accepted by update_e0.translated). Amendment L3 (sm_patch LAION image root), CPU-checked; blocked dir moved to _blocked/L_smoke_path_root_20261120; restarted.
- 2026-11-21 05:17 LAION seed-1 phase complete (PO_LR + PO_LR_ALL, 6 streams x 6 domains). pipeline18 stopped at A0 seed 2: run_sm8 requires tag seed<k> for seed != 1. Remaining LAION seeds 2-3 relaunched as pipeline19.sh with tags seed2_laion / seed3_laion (directory name only; no collision with ImageNet-C seed2/seed3 runs).
- 2026-11-21 05:30 **LAION-C seed 1 (3060), DOCO+P1 energy vs VRDD-K1 (PO_LR pred + PO_LR_ALL energy), mean of 6 domains:**
  Places 24.13/65.13/33.58 -> 25.39/65.42/34.72 (d +1.26/+0.30/+1.14); Textures 21.73/56.82/30.13 -> 23.28/69.10/33.02
  (+1.55/+12.28/+2.89); iNaturalist 16.58/65.01/25.44 -> 21.84/78.97/33.20 (+5.26/+13.97/+7.76); SUN 23.24/62.80/32.60 ->
  25.52/73.24/36.51 (+2.27/+10.44/+3.91); SSB-Hard 25.62/52.17/32.35 -> 26.09/54.50/31.89 (+0.46/+2.34/-0.46); NINCO
  20.44/56.28/28.70 -> 23.00/55.79/30.20 (+2.56/-0.48/+1.50). **Mean ACC +2.23, AUROC +6.47, H +2.79.** ACC gains are
  per-domain (e.g. iNat glitched +12.48, vertical_lines +8.03), not one collapse; geometric_shapes/sticker ~0 (ACC < 10).
  Single seed; seeds 2-3 running (pipeline19). H here = per-domain harmonic mean of ACC and energy AUROC, averaged.
- 2026-11-21 DB0 results (5080, seed 1, from the 5080 session): G-CLS FAIL (best source-only ACC: CLIP-L 63.55, DINOv2-L 62.21 vs VRDD 66.09/66.38);
  G-DET PASS only via dinov2_l14_lc (SSB-Hard fused 69.12 vs VRDD 66.50; Places 86.28 vs threshold 86.25, margin +0.02);
  G-ENS (info): VRDD + DINOv2-L ens-ACC 69.95 / 70.20 (rho 0.51), + CLIP-L 69.09 / 69.28, + ViT-L 68.10 / 68.32.
  Caveat: DB0 fused AUROC uses domain-wide ranks (offline). DINOv2-L selected post hoc on Places/SSB -> these become dev streams.
- 2026-11-21 Priority set by the user: method-winning experiments before extra test datasets (CIFAR).
  PROTOCOL_DB1_DEV.md frozen (dev = Places + SSB-Hard; test = other 4 ImageNet-C streams, LAION-C, CIFAR; online fusion
  rules; DOCO + same candidate as attribution control). Stage E1 script db1_e1_fusion.py (CPU), synthetic end-to-end test OK.
- 2026-11-21 **DB1 E1 (5080, dev):** best online VRDD + DINOv2-L = LOGP+ZRUN, dev ACC 70.63 / AUROC 77.90 / H 73.76
  (VRDD alone H 70.59). DOCO + DINOv2-L same rule: ACC 70.47 / H 73.40 -> VRDD margin shrinks to +0.16 ACC / +0.36 H.
  ZRUN online >= RANK offline. CONF weighting worse than LOGP. Amendment D1 to PROTOCOL_DB1_DEV (final-test rule fixed to
  3/4 ImageNet-C test streams + LAION-C mean; fixed-weight controls; CDIM arXiv 2611.04489 recorded as related work).
  Analysis A/B script (db1_ab_complementarity.py, info only) + PROTOCOL_DB1_E3_DRAFT.md (frozen-anchor co-adaptation).
  5080 CIFAR pilot A0 failed (head size 1000 vs 10 in run_cifar A0 path) - deferred per priority.
- 2026-11-21 **DB1 analysis A/B (5080, dev, info only):** known samples, VRDD vs DINOv2-L: both correct 53.0%, only DINO
  9.2%, only VRDD 13.1%, both wrong 24.7% (fusion correct in 5.9% of those). Oracle selection 75.3%. Best label-free picker
  dmaxp AUROC 0.815; hard selection (MINENT) and confidence weights (CONF) already lose to LOGP in E1, so per-sample
  reliability weighting is capped at roughly +0.5-0.8 ACC: dropped as a main direction. Fixed-weight grid: 50/50 best
  (H 73.76), whole grid within 0.3 H. DINO pushes 64.9% of Places unknowns towards "known" (weak far-OOD detector).
  E4 extraction running on the 5080. PROTOCOL_DB1_E3.md frozen (co-adaptation, arms PO_LR_XD05/XD10), harness run_xd.py
  (copy of run_sm10 + XD; CPU mock test OK), db1_e3_analyze.py (synthetic test OK), chain_e3.sh for the 5080.
- 2026-11-21 **VRDD-1x table (PO_LR prediction + energy of the same logits, no extra path; 3060; diag/vrdd1x_table.py,
  VRDD1X_TABLE_3060.txt).** ImageNet-C, 6 streams x 3 seeds: DOCO 65.26 / AUROC-ent 82.43 / H-ent 72.48 (energy: 83.55 /
  72.89); VRDD-1x 66.44 / 83.49 / 73.61 -> dACC +1.18 (all 6 streams positive, 31-39/45 domains), dH +1.13 vs DOCO-ent,
  +0.72 vs DOCO-energy; AUROC vs DOCO-energy -0.06 (the 1x AUROC gain is the score change, not the method).
  VRDD-2x (separate detection path): AUROC 86.10, H 74.57 (+1.68 vs DOCO-energy). LAION-C (seed 1; Places 3 seeds):
  VRDD-1x 24.21 / 61.77 / 32.52 vs DOCO-energy 21.79 / 59.23 / 30.23 -> dACC +2.42, dAUROC +2.54, dH +2.28;
  SSB-Hard negative (H -1.23).
- 2026-11-21 E4 result logged (source-bank kNN weak; +0.15 H, D1 kept). Amendment D3: stage E5 = causal target-memory graph on DINOv2 features (GRAPH label propagation, TKNN target-bank OOD, DIS branch-disagreement OOD), run for VRDD and DOCO. Script db1_e5_graph.py (synthetic test only: causal, first batch no graph). Prompt SETUP_5080_DB1_E5_PROMPT.md. No result yet.
- 2026-11-21 Amendment D3a (external critique, before any E5 result): E5 script extended with MAJ/PROTO baselines, ORACLE geometry ceiling, both-wrong rescue/harm, neighbour purity vs pseudo-label accuracy, memory contamination, DIS failure modes, per-domain deltas; 4-part decision rule; graph-as-E3-teacher not allowed from E5 alone. GRAPH/TKNN/DIS logic unchanged from ebfe000. Synthetic end-to-end test only. Prompt SETUP_5080_DB1_E5b_PROMPT.md (v1 report kept as _v1 if the first prompt already ran).
- 2026-11-21 E5 result (5080, dev): REJECTED. GRAPH best H 72.39 vs D1 73.76; ACC down on all 30 domains at beta 1; TKNN inverted (39.8); DIS 67.2; purity 16.4% vs pseudo acc 76.7% -> geometry-limited (M=4096 ~4/class, recorded limitation). DOCO identical. Post-hoc DINO directions exhausted; E3 pending.
- 2026-11-21 Critique: E3 supervises only natively admitted + fused-known samples, while the ACC bottleneck (D11) is the 33.5% routing-rejected knowns (ACC 38.5% vs 81.6%). Counter-evidence already logged: U1 oracle-clean admission ceiling +0.63 ACC; SM10 raised ID recall 0.655->0.780 for +0.12. Added audit R (db1_rejected_audit.py, CPU, info only): per-arm ACC on admitted vs rejected knowns (branch / DINO / fused / either), E3 - PO_LR on the SAME PO_LR-rejected population, and the potential extra pool (rejected & fused z>0 & branches agree): coverage, unknown contamination, label acc. Prompt SETUP_5080_DB1_AUDIT_R_PROMPT.md (after E3 chain). Synthetic test only.
- 2026-11-21 Backbone screening deferred (agreed). Paper audit BACKBONE_AUDIT_DRAFT.md (web-checked: DINOv3-L has no official IN-1K head, only 7B; community MIT probe 87.44; EVA-02-L ft_in1k has a supervised head 89.57 but 448px; SigLIP2/PE/EVA-CLIP zero-shot). E3R_ANALYSIS_PLAN.md: criteria for Q1-Q4 fixed before E3/R results are read. No E2 before applying it.
- 2026-11-21 E3 result (5080 seed1 dev): REJECT. XD05 alone +0.80 vs PO_LR (gate +1.0), fused +0.43 ACC / +0.52 H vs DOCO+cand (gate +1.0); XD10 weaker (+0.60; +0.23/+0.41). lambda 0.5 > 1.0. Student gain mostly redundant with fusion (+0.80 alone -> +0.27 fused). No collapse. Audit R next (CPU).
- 2026-11-21 E3 diagnostic script db1_e3_diag.py (CPU, exploratory): rejected-known top1/top5/rank for branch/DINO/fused, XD_REJ coverage-purity grid (z>t x agreement), complementarity (both-wrong, error phi, disagreement) per arm incl. DOCO, XD vs PO_LR rescue/harm with DINO-already-right share, update audit from xd_stats (exact selection reconstruction check; pseudo-label acc approximated from saved logits, gap measured by logged vs reconstructed flips; no gradients stored). Added to SETUP_5080_DB1_AUDIT_R_PROMPT.md. Synthetic test only.
- 2026-11-21 E3+R evaluated (E3R_RESULT.md). Preregistered: Q1 FAIL, Q2 not substantive, Q3 reaches rejected (+1.96 vs +0.11), Q4 UNDETERMINED (letter of (c) met but its no-transfer premise contradicted by Q3; a/b not met). Exploratory: selection reconstruction exact; 25.4% of E3 CE targets are unknown samples (SSB 35.5%); gain mostly absorption of DINO (net +0.55 of +0.81 on DINO-right samples); complementarity slightly down. Decision: no XD_REJ, no E2; at most one test E3C (XD05, selection z>1.0) with stop rule -> if primary gate fails, dual-backbone line STOPPED. Awaiting user approval; nothing launched.
- 2026-11-21 Fast-slow design request: FusionNet-FR verified as a time-series forecasting paper (DualNet-style); only the principle is borrowed. DESIGN_FAST_SLOW_DRAFT.md: diagnosis table (near-miss knowns: true-class median rank 1.2-1.4, fused top-5 77%), candidates K1 CN-TSR (chosen), K2 slow-structure anchor (conditional), K3 slow-gated admission (rejected by U1/SM10). Amendment D4 freezes E6 settings and GO/NO-GO; E3C withdrawn on NO-GO. db1_e6_tsr.py synthetic test only. Prompt SETUP_5080_DB1_E6_PROMPT.md.
- 2026-11-21 E6 script extended (method, settings and D4 gates unchanged): in-top-5 accuracy of LOGP vs prototype choice (all / rejected / both-wrong, truth-in-top-5 subsets), prototype-noise check with 5+5 images/class, bank self-NCM index sanity, EMA update unknown share and samples/batch, strictly-prior WHT variant (diagnostic only, not selectable), rescue/harm as % of LOGP errors / LOGP-correct, explicit PREREGISTERED D4 block (selection on dev H over norm x beta x {ZRUN_E, ZRUN_E_CC}) and identical-config attribution VRDD vs DOCO. Synthetic test only.
- 2026-11-21 CoupledShift-OCTTA audit (COUPLEDSHIFT_AUDIT.md, CPU/read-only): gap matrix (no independent ID/OOD severity found; DOCO loader couples them; prevalence varied only as fixed ratios: DOCO kappa 0.1-0.5, Li & Shelhamer TMLR 2026 25/50/75%), factorial design + pilot (2x2 severity x 3 prevalence x 5 corruptions, ~4-5 GPU h), metrics incl. prevalence-invariance of AUROC, corruption-only shortcut control, GO/NO-GO fixed before pilot. Found: make_C_corruption uses unseeded global np.random (needs per-image seeding for a benchmark). Decision: not an independent Q1 paper on current evidence; lower priority than E6. Read-only inventory.py + prompt SETUP_5080_COUPLEDSHIFT_INVENTORY_PROMPT.md.
- 2026-11-21 Metric audit OS-UR: retrospective paired validation (CPU, 3060, Places365, 11 arms + 3-seed A0/PO_LR/PS_LR). Preregistered letter GO, but cond1 met only via A0X (identical to reference) and an exploratory seed-noise null (DOCO seed2/3 vs seed1: CVaR10 -3.80/-2.23, conflict ~50%) shows CVaR10/conflict are noise-dominated; PO_LR channel conflict (Net_U < 0 in 3 seeds) is already visible from AUROC. Verdict: no GPU replay on this basis; per-update OS-UR untested. METRIC_AUDIT.md section 7.
- 2026-11-21 E6 (5080 dev): NO-GO. Best WHT b0.5: ACC -0.26, H -0.13 vs D1; prototype choice in top-5 68.4% vs LOGP 79.1% (better only on both-wrong 25 vs 10); NCM 57.5 < DINO head 62.2. CN-TSR stopped; dual-backbone stopped as main route; E3C withdrawn.
- 2026-11-21 Closed-set CTTA prep (no GPU): native path audited (octta_closed_main -> load_imagenetc_with_ood NUM_OOD 0; robustbench 5000-id subset = OCTTA ID images, 997 classes; shuffle seed 1, drop_last -> 78x64 = 4992/domain). closed_lists.py: replicated order equals native loader on 3060 torch 2.0.1 (order sha 682f9ab0). build_p1_closed.py: archived-runtime P1 path with in-memory count gates 4992/0/78, ACC-only parity, NUM_OOD 0 (static check OK). closed_source.py: native source + P1 transform (config copy check OK). PROTOCOL_CLOSED.md draft: 2x2 arms (A0, A0_ALL, PO_LR=VRDD-1x, PO_LR_ALL) + Source, 3 seeds, H1 PO_LR-A0 >= +0.5; ~3 h GPU, peak VRAM <= 7.5 GiB. Branch separation not testable in closed set (no detection task). Prompt SETUP_5080_CLOSED_PROMPT.md (CPU checks only).
- 2026-11-21 Strategy revision audit (AUDIT_FEATURE_FUSION.md): number reconciliation (paper 61.5 / reproduced A0 64.04, P1 65.57 / VRDD-1x 66.44 6 streams x 3 seeds / D1 70.63 = 2 dev streams seed 1 5080; 'VRDD ~68' matches no single-model row); architectures compared; DINOv2 _lc head already uses last-4-block CLS + mean patch (E6 used 1/5); linear concat probe = jointly fitted logit-additive fusion; new hypothesis H_F with F1 frozen probe diagnostic (P0-P4, GO >= +1.0 over max(LOGP orig, LOGP retrained)), F2 conditional. Needs ~1.5 h GPU approval; nothing run.
- 2026-11-21 Closed-set: 5080 built P1-closed (COMPLETE, DOCO+P1 closed mean ACC 64.93, smoke = build on domain 00); harness A0 check BLOCKED (config identity: SM process loaded NUM_OOD 5000). Amendment C1: run_sm_closed.py wrapper (same runtime patch + closed domain_metrics, latent AUROC crash fixed before it occurred), run_stream_closed.sh (closed_ log prefix). Prompt SETUP_5080_CLOSED_RUN_PROMPT.md (A0 parity gate, then Source + A0_ALL/PO_LR/PO_LR_ALL seed 1; needs approval).
- 2026-11-21 F1-A amendment (before any F1 run): scope frozen-only (NO-GO does not refute adaptive fusion), MLP single-backbone controls P5/P6 at equal budget, source split files[10:60]/[60:70] disjoint from D2 bank and ImageNet val, ViT source geometry Resize256+Crop224, fixed probe configs + wd selection on source val only, decision vs interpretation split. Scripts f1_extract.py (GPU, parity gates) and f1_probe.py (CPU; synthetic smoke OK). DESIGN_INTERACTIVE_DB.md: A = DCP (DINO-conditioned prompts, zero-gated cross-attention read-out trained only by VRDD's label-free loss, detection isolated; chosen) and B = BTX (bidirectional token exchange; not chosen); H_DCP gates, shuffled-conditioning and DOCO_DCP controls, S1/S2 smoke. Prompt SETUP_5080_DB1_F1_PROMPT.md (needs approval).
- 2026-11-21 DCP audit (AUDIT_DCP.md, CPU only): prompts verified [1,8,768] input-level after CLS, single injection point; DCP only on the classification arm, detection = PO_LR_ALL energy (unconditioned), routing unconditioned. dcp.py module + dcp_unit_test.py (pinned ViT-B, native doco loss): T1 forward bitwise, T2 dL/dP equal, T4 3-step trajectory bitwise with frozen read-out (both inits); gradient flow: gate0 read-out barely learns (offset 7e-4 after 3 steps), wo0 (W_o=0, g=1) learns from step 1 (offset 0.10) -> wo0 chosen. Test bug fixed (deepcopy keeps patched closure). Loss analysis: L_stat permutation-invariant, L_reg anchors to corrupted raw structure; shuffled-in-batch tokens isolate per-sample semantics from domain-level info. Note: an earlier test run created a small CUDA context on the 3060 (CUDA_VISIBLE_DEVICES empty does not hide GPUs on Windows); test now refuses to run with CUDA visible. S1/S2 stop rules defined; run_dcp.py harness still to implement.
- 2026-11-21 DCP harness implemented (no GPU): run_dcp.py (copy of run_xd, asserted edits, 9 DCP arms), dcp.py (read-out, DCPOptimizer, token routing, select_tokens, state), dcp_harness_test.py + dcp_unit_test.py all pass on CPU (incl. bitwise round trip / domain switch, step-1 gradient audit); bug fixed: read-out registered as PromptViT submodule would change state_dict. dcp_analyze.py (S1/S2 gates, moment-hacking criterion fixed), dcp_s1.sh / dcp_s2.sh, prompt SETUP_5080_DCP_SMOKE_PROMPT.md (needs approval). run_sm_linux allowlist + run_dcp.
- 2026-11-21 User authorised GPU for DCP S1 -> S2 (only). Added dcp_analyze s2-report (info after GO: ACC, AUROC/H with unchanged PO_LR_ALL detector and D1 fused, rescue/harm, paired vs shuffled, gradient/offset summaries, runtime/VRAM; synthetic test OK); dcp_s2.sh runs it only on GO and never starts full dev. Prompt SETUP_5080_DCP_SMOKE_PROMPT.md rewritten (waits for any other GPU job incl. F1/closed-set, S1 -> S2 chained, stop rules, artefacts kept and small files committed).
- 2026-11-21 User asked to use ~12 h unattended. Full dev only after S2 GO (frozen rule kept). Amendment I2: dcp_analyze full (H_DCP gates a-d, synthetic test OK) frozen before any run. night_chain.sh: S1 -> S2 -> full dev (paired/shuffled/CLS/DOCO_DCP x 2 dev streams) if GO -> closed-set seed 1 -> F1; prompt SETUP_5080_NIGHT_PROMPT.md.
- 2026-11-22 pipeline19 DONE (216/216 runs, LAION-C seeds 2-3, 3060). **LAION-C 3 seeds (3060), diag/vrdd1x_table.py, mean of 6
  streams x 6 domains:** DOCO+P1 ACC 21.94 / AUROC-ent 57.85 / H-ent 30.14 (AUROC-energy 60.06, H 30.47) -> VRDD-1x 24.32 / 62.12 /
  32.68 (dACC +2.38, dAUROC +4.28 vs ent, dH +2.55 vs ent / +2.21 vs energy); VRDD-2x AUROC 65.47, H 33.12. SSB-Hard is the only
  stream with dH < 0 (-0.31 / -0.51). Per-domain wins (ACC) 11-13/18 per stream. Seed 1 DOCO = LAION_P1 cache, seeds 2-3 DOCO = harness
  A0. ImageNet-C 3 seeds unchanged (VRDD-1x dACC +1.18, dH +1.13 / +0.72).
- 2026-11-22 5080: data SSD (NTFS, MFT/MFTMirr mismatch) now read-only at /mnt/data_recovery; no chkdsk on Ubuntu, not remounted.
  Writable symlink overlay $HOME/DOCO_5080_rw (port_5080/rw_overlay.py; complete domains linked, partial ones left out, nothing
  copied). The night chain of 2026-11-21 never started (PC rebooted about 18:38; last run closed A0 d0 17:49, partial).
- 2026-11-22 DCP S1 BLOCKED (5080) after all 156 batches of Places d0: 'DCPOptimizer' object has no attribute 'state_dict'
  (runtime boundary save). DINO parity gate passed (b0 0.00765, b1 0.00611 <= 0.05); peak VRAM 7.16 GiB. Fix (code, no protocol
  change): DCPOptimizer.state_dict / load_state_dict / param_groups / defaults delegate to the prompt optimizer (read-out stays in
  dcp_state.pt); CPU test T11 added (pass). Protocol breach by my code: run_dcp used torch.hub.load("facebookresearch/dinov2") which
  DOWNLOADED the dinov2 repo + dinov2_vitl14_pretrain.pth + linear4 head into reproduction_setup/.runtime/torch-cache/hub on the 5080
  (old hub cache was not on TORCH_HOME). Files kept (not deleted). DINO loading in run_dcp and f1_extract now goes through
  dcp.load_dinov2_lc_local (local hub only, refuses if missing; no download possible).
- 2026-11-22 DCP S1 PASS, **S2 NO-GO** (5080): lr_U 1e-4 mean dACC +0.08 pp (+0.60 / -0.44), lr_U 1e-3 -0.88 pp; DCP - shuffled
  +0.59 pp (info). DCP stopped under the frozen rule (AUDIT_DCP.md result note).

## 2026-11-22 Diagnosis: update-set conflict (conflict_diag.py, CPU, descriptive, no selection)
Existing 3060 runs, 3 seeds, ImageNet-C (90 units) and LAION-C (36 units). FILTERED = DOCO routing update set (A0, PO_LR);
ALL = every sample updates (A0_ALL, PO_LR_ALL). Report: research_integration/strong_method/diag/CONFLICT_DIAG/REPORT.md.
- Trade-off confirmed: PO_LR_ALL - PO_LR dACC -3.40 / dAUROC +2.61 (82/90, p 8.5e-13) on ImageNet-C; -6.55 / +3.35 (27/36)
  on LAION-C. Same for plain DOCO: A0_ALL - A0 seed 1 -2.12 / +3.56 (15/15), seed 2 -2.27 / +3.01 (10/10).
- Mechanism (energy): ALL lowers unknown energy (7.98 -> 7.54) with known energy unchanged (8.77 -> 8.76); d' 1.64 -> 1.97.
- Progressive erosion NOT supported: ImageNet-C gap flat along the stream (slope -0.05 pp/domain, p 0.24; first 5 +2.89,
  last 5 +2.59); LAION gap shrinks (slope -1.09, p 0.03). FA_U of the filtered arms flat (~29% IN-C, ~38% LAION).
- Consequence for framing: the conflict is a static property of the update set (present from domain 0), not a drift or a
  growing feedback loop. Time-erosion claims must not be made.
- 2026-11-22 **Capacity control (capacity_control.py, CPU, 3 seeds, descriptive):** AUROC: 1 ALL prompt (PO_LR_ALL) beats 2 FILTERED
  prompts (PO_LR + A0 / PO_LR + PO_LR other seed) by +1.63 / +1.89 (IN-C, 72-78/90) and +2.73 / +2.01 (LAION, 22/36, 21/36).
  **H at equal 2x compute: VRDD-2x - (PO_LR + PO_LR other seed) +0.17 (49/90, p 0.10) on IN-C and -1.94 (3/36, p 3e-7) on LAION;
  vs PO_LR + A0 +0.27 / -1.20.** The detection path's AUROC gain is outweighed by the ACC gain of a FILTERED ensemble. The
  decoupled path is not an H advantage at equal compute. Audit: research_integration/AUDIT_BUKTI_VRDD_SEMPRO.md.
- 2026-11-22 5080 closed-set chain stopped at seed 1 A0_ALL batch 0 (parity False). Harness bug: run_sm8 held A0_ALL (upd A0) to
  bitwise A0 parity; fixed (seed-1 parity only for non-_ALL arms), PROTOCOL_CLOSED Amendment C2. Same condition exists in run_sm5/6/10,
  run_xd, run_dcp (not used for A0_ALL seed 1; left unchanged). Resume prompt SETUP_5080_CLOSED_RESUME_PROMPT.md.
- 2026-11-22 Closed-set second stop (A0_ALL s1 d0, end-of-domain A0 boundary parity). Same bug in a second gate, missed in C2; fixed (Amendment C2a). Resume prompt updated (_blocked_rw on local disk).

## 2026-11-22 — Final system (VRDD+DINO) tables, RTX 3060, seeds 1-3 (FREEZE_DB1_SYSTEM.md)
DINO inference finished (126 domains, exit 0); `final_system.py` run on CPU -> FINAL_SYSTEM_TABLES.md / _PER_DOMAIN.csv / _2X2.csv.
- IN-C test (4 streams, 60 units): VRDD+DINO − DOCO+P1 ACC +5.76, H +4.79, AUROC +2.74 (59/60, 58/60, 55/60 wins). Inside the system VRDD − DOCO (both +DINO): ACC +0.38, H +0.70 (58/60), AUROC +1.21.
- LAION-C (36 units): VRDD+DINO − DOCO+P1 ACC +5.26 (sign p 0.62, 20/36), H +4.58 (Holm p 0.081, sign p 0.87), AUROC +6.46 (28/36). VRDD inside system: H +1.93 (22/36).
- Most of the system ACC gain is DINO (DOCO+DINO − DOCO +5.38 IN-C); VRDD's exclusive corrections survive fusion (V+D- cell: 77.6% vs 59.4% right).
- LAION unit-level significance is weak (wins ~50-60%); report seed-level and per-unit, not only means.
- Compute: VRDD+DINO 3.19x DOCO runtime, 18.8 GiB concurrent peak.

## 2026-11-23 — CRD-DEV (compensation response discrepancy) — FAIL
Protocol frozen 78524c9 before computation. Places365 dev, 3 seeds, B = E_d (PO_LR_ALL energy) 86.40 AUROC.
S1 = E_d−E_c 76.00 (−7.0 to −13.3), S2 = −‖z_c−z_d‖ 73.35, S3 = z-combo 83.23 (−2.2 to −4.2). No variant reaches B+1.0 on any seed.
The discrepancy is a real but weaker signal (AUROC ≫ 50, orientation as predicted) and adding it to E_d hurts; it is
largely redundant with/noisier than E_d. SSB-Hard (descriptive) same picture. Direction closed; not taken to held-out.

## 2026-11-23 — Closed-set CTTA seeds 1-3 (5080; PROTOCOL_CLOSED + C2/C2a) — H1 PASS
Mean ACC over 15 domains (3 seeds): Source 55.16, A0 65.00, A0_ALL 63.99, PO_LR 65.58, PO_LR_ALL 64.60.
H1 (PO_LR − A0 >= +0.5, >= 2/3 seeds, >= 9/15 domains): +0.58, seeds +0.51/+0.70/+0.54, 10/15 domains -> PASS (margin small).
Reading: PO_LR's gain is not an open-set routing artefact; it holds without unknowns. ALL costs ACC even without unknowns
(A0_ALL−A0 −1.00, PO_LR_ALL−PO_LR −0.98) vs −3.40 in open-set IN-C (3060, PO_LR_ALL vs PO_LR): roughly 1/3 of the open-set
ACC cost of ALL is not explained by unknown contamination (cross-machine, descriptive only; not a paired comparison).
Artefacts: setup-5080 531f753, research_integration/port_5080/closed_runs/.

## 2026-11-23 — PROTOCOL_SM11 frozen + harness (no GPU here)
SAR ViT setting verified in official code (sar.py/main.py): LN weight+bias blocks 0-8, SGD m 0.9, lr 1e-3 @ bs 64.
Arms PO_LR_LN3 (LN lr 1e-3) / PO_LR_LN4 (1e-4): PO_LR + persistent SGD on 36 LN tensors, refine steps only, joint
backward; raw L_reg anchor with original LN; ln_state.pt across domains; compact boundary written with original LN.
run_sm11.py generated from run_sm8.py by asserted replacements (run_sm8 untouched). sm11_unit_test.py (CPU, pinned
ViT-B, native loss) U1-U7 ALL PASS (LN step and prompt grad exact, bootstrap bitwise, raw anchor bitwise, round trip).
sm11_analyze.py (synthetic test OK), sm11_screen.sh, run_sm_linux allowlist + run_sm11. User authorised the 5080 screen.
Prompt SETUP_5080_SM11_PROMPT.md. Earlier in this session: DCP S2 NO-GO recalled (+0.08 pp); detection-gated update
= SM10 (+0.12, FAIL) so not re-run.

## 2026-11-23 — SM11 result (5080, Places365 seed 1): FAIL
Selected PO_LR_LN4 (66.45): dACC +0.36 vs PO_LR 66.09 (gate +0.50), 8/15 domains up (gate 9), min -2.30 (gate > -5).
PO_LR_LN3 66.01 (-0.08, 7/15, min -2.95). LN drift grows without saturating (LN3 0.96 -> 2.49 -> 3.25 at d0/d7/d14).
AUROC unchanged by design (detection path PO_LR_ALL). No held-out amendment (conditional on PASS). Artefacts f431aa4.
Design decision (user discussion): classification ensemble has no claimable diversity (d21: error rho 0.81-0.84, both-wrong
same label 69-74%, oracle any-of-3 ~72% vs 67.5%); equal-compute ACC advantage ~0 (C1). DINO as frozen extra member is a
backbone confound, not a TTA contribution; to be removed from the proposed method (at most a backbone-generality test).

## 2026-11-23 — d23 contamination gap (CPU, 5080 outputs only; diag/d23_contamination_gap.py, logs/d23_contamination_gap.json)
Known ACC closed-set (no unknowns, 78 all-known batches) minus open-set Places365 (156 mixed batches), seed 1, same 4992
knowns/domain: PO_LR 65.44 vs 66.09 -> gap -0.65 (closed better on 5/15; min -2.10 motion_blur, max +0.78 fog);
A0 (DOCO+P1, mean only) 64.93 vs 65.48 -> -0.54. Closed A0 seed means 64.93/65.20/64.86.
Reading: unknown contamination does not lower DOCO-style known ACC here; the open stream is even slightly better.
Confound: 2x adaptation steps in the open stream (net effect of contamination + extra steps is <= 0, so the
contamination cost itself is bounded by the step benefit, not identified). Harm from unknowns appears only when they are
admitted (ALL: -1.00 closed vs -3.40 open, cross-machine, descriptive). => On IN-C/Places365 there is no OCTTA-specific
known-ACC loss left to recover behind DOCO's filter; the OCTTA-specific cost sits on the detection side (filtering vs AUROC).
Scope: one OOD stream, one seed, step count not matched.

## 2026-11-23 — d24/d25 prototype-head ceilings + instance-recurrence check (CPU, 3060 PO_LR Places365 seed 1)
d24 (diag/d24_proto_ceiling.py, logs/d24_proto_ceiling.json; memory strictly from prior batches): BASE 67.15;
T3A pseudo-label all-sample memory +0.70; knowns-only memory (perfect detection gate) +1.18; logit fusion +0.86;
TRUE-label memory +12.23 (continual) but -3.49 with per-domain reset; pseudo-label reset -3.42.
d25 (diag/d25_proto_recurrence.py, logs/d25_proto_recurrence.json): leave-own-image-out (remove the same image's
contributions from earlier domains; id = file basename): PL_ALL +0.70 -> -1.81; true-label ceiling +12.23 -> -3.97.
Domain 0 (no earlier copies) T3A -3.55 vs BASE.
Reading: the T3A ACC gain on continual IN-C (D10 +0.75..+0.86, d24 +0.70) is ENTIRELY instance recurrence: IN-C repeats
the same ImageNet-val knowns in all 15 domains and a continual memory recognises them. Without recurrence a prototype
head is worse than the linear head, even with perfect labels. Prototype/T3A route closed for the classification branch.
Benchmark note: any memory-based OCTTA/CTTA method evaluated on continual IN-C can exploit this recurrence; worth a
leave-own-image-out control whenever a method keeps a sample/feature memory across domains.

## 2026-11-23 — Shared-trunk decoupled OCTTA on DINOv2: literature check + CPU prep (no GPU)
Direction agreed with user: DINOv2 as the ADAPTED single backbone (not a frozen extra member); contribution = shared
trunk [0,k) computed once + two prompt branches on [k,24) (FILTERED cls / ALL detection) + raw anchor path.
Lit (research_integration/shared_trunk/DESIGN_SHARED_TRUNK.md): ROSETTA (arXiv 2604.01589) already names the ID-OOD
trade-off and decouples it at loss level in one BN-adapted ResNet -> trade-off framing not novel; UAPA (2611.04689)
frozen reference for detection; LU-OSTTA (WACV 2026) unknowns as cues; EcoTTA/MECTA/SURGEON partial-memory TTA ->
partial backprop not novel. No match found for shared-trunk + separate adapted branches in OCTTA (4 searches).
Code prompt_dino.py + unit_test.py (CPU, real dinov2_vitl14_lc weights): T1-T7 ALL PASS (raw == hub logits 9.5e-7;
native DOCO step runs; grads only in prompts). Bug fixed before any run (k=24 stripping). Saved-activation estimate
batch 64 (CPU fp32 upper bound): k0 63 GiB, k12 32, k18 16, k21 8 -> full-depth DOCO-DINOv2 unlikely on 16 GB; fair
baseline must share k. Next: protocol freeze, then 5080 screen (needs GPU approval; source stats + DINO stream harness).

## 2026-11-23 — PROTOCOL_ST1 frozen (shared-trunk decoupled OCTTA on DINOv2-L; no GPU run yet)
Arms B0 frozen DINO, B1 DOCO-DINO (FILTERED), B2 DOCO-ALL-DINO, S ours (p_c FILTERED cls + p_d ALL energy on a shared
trunk [0,k)), B_best (strongest single run). Tuning: Places365 dev seed 1, 5-domain sub-stream (00,03,06,09,12),
identical grid for both populations: k {18,21} (+12 if VRAM <= 15 GiB) x lr {0.01,0.03,0.1}; other DOCO HPs native.
Selection fixed: B1/B2 by H; S cls by ACC, det by AUROC, shared k, pair by H. Screen gate (Places 15 domains):
H(S)-H(B_best) >= +1.0, ACC(S) >= ACC(B1)-0.3, AUROC(S) >= AUROC(B1)+1.0, no domain dH < -3. Test = Textures, iNat,
SUN, NINCO + LAION-C, seeds 1-3, claim rule as FREEZE_DB1_SYSTEM. Stage 0 GPU smoke gates G0a-c need approval.

## 2026-11-23 — ST1 harness for the 5080 (CPU-tested; no GPU run)
research_integration/shared_trunk/: run_st.py (arms B0/B1/B2/S, native DOCO on PromptDINO, per-domain resume state,
DINO eval transform on P1 sample-list order), st_source_stats.py (DOCO entropy rule, deterministic ImageNet-train order),
st_stage0.py (G0a parity, G0b VRAM, G0c lists), st_analyze.py (frozen ST1 selection + screen gate), st_chain.sh
(stage0 / tune / screen), harness_test.py: H1-H6 ALL PASS on CPU (real weights, synthetic images): resume bitwise,
real S == B1/B2 assembly bitwise with one trunk compute per batch, B2 admits all with native routing, B0 == hub.
CPU timing hint (batch 8, k=21): S 8.6 s vs B1 6.4 s per 2-batch domain (1.34x). Prompt SETUP_5080_ST1_STAGE0_PROMPT.md
(Stage 0 only).

## 2026-11-23 — ST1 critical review (user questions; no GPU)
Cost correction: DESIGN_SHARED_TRUNK.md 3a. Native DOCO runs ~2 prompted top passes per image per branch (routing +
id/ood), so S(k=18) ~2.4-2.7x a plain DINO forward (not 1.5x), S/B1 1.46-1.58; k=21 S/B1 1.29-1.37 (CPU test 1.34).
Sharing saves ~27-30% vs separate B1+B2. Rough FLOP scale: S(k=18) is of the same order as the VRDD+DINO system
(measured 3.19x DOCO ViT-B) -> no efficiency claim vs our own system, only vs unshared/full-depth DINO adaptation.
Key structural fact: shared trunk is accuracy-neutral by construction (harness H3: real S == B1/B2 assembly bitwise).
Decision proposed: ST1 = engineering baseline, gated by a 2-run conflict probe (B1/B2 at k18 lr0.1, 5-domain sub-stream).

## 2026-11-23 — d26 mechanism of the FILTERED-vs-ALL detection effect (CPU, 3060 Places365 seed 1)
d26b (pre-stated M1-M5; diag/d26_mechanism.py): ALL lowers unknown energy far more than known (PO_LR pair dE_u -0.66 vs
dE_k -0.08; A0 pair -0.41 vs -0.23). M3 confirmation loop NOT supported (FILTERED deficit does not grow along the stream;
leak/gap correlations lead +0.27 / lag -0.20 = regression-to-the-mean pattern). M4 attractor NOT supported (unknown
top-10 class share 0.16 both). The swap decomposition read-out was confounded by a common location shift -> discarded.
d26c (EXPLORATORY, after d26b; diag/d26_magnitude.py): removing feature magnitude (energy of S*normalize(f)) shrinks the
ALL gain from +3.56 to +0.58 (A0) and +6.69 to +1.57 (PO_LR): ~77-84% of the detection gain is CLS-norm magnitude;
direction-only (max-cos) gain +0.11 / +1.38. Norm-only AUROC: FILTERED 47.0 / 40.0, ALL 65.1 / 73.8.
d26a source (unadapted = DOCO raw path) logits on a subset (batches 0,10,..,150; parity 1.0 on 3 domains after fixing the
transform to P1 CenterCrop+Normalize 0.5). d26d (diag/d26_rawmag.py): source norm AUROC 31.4 (unknown norms LARGER than
known under corruption: 38.9 vs 35.2). Adaptation shrinks norms; per-image ratio arm/source known vs unknown:
A0 0.91/0.83, A0_ALL 0.90/0.75, PO_LR 0.92/0.87, PO_LR_ALL 0.95/0.63. Pre-fixed candidate RAWMAG (raw magnitude x adapted
direction) REJECTED: 62.6-67.4 vs energy 79.5-86.9.
Reading: the decoupled detection branch works because moment matching over the WHOLE batch selectively shrinks the
inflated CLS norms of unknowns (the source model's norm ordering is inverted under corruption); FILTERED matching corrects
it only partially. Close to ROSETTA's l1-norm suppression of detected csOOD (overlap to cite), but here without a detector.
Open hypothesis (not tested, needs GPU + protocol): decouple by feature COMPONENT inside one branch (direction from
FILTERED alignment, magnitude from an all-sample norm term) instead of by branch.

## 2026-11-23 — d27 oracle magnitude/direction composition (CPU, exploratory, Places365 seed 1; diag/d27_compose.py)
f = r_X * u_Y across paired arms (same images). PO_LR|PO_LR_ALL: (r_F,u_F) 67.15 / 79.95; (r_A,u_A) 64.48 / 86.64;
(r_A,u_F) 67.14 / 86.95; (r_F,u_A) 64.48 / 73.30 (ACC / AUROC energy). A0|A0_ALL: 65.95/80.94, 63.82/84.49, 65.94/84.32,
63.82/76.70. Direction drift F vs A: cos knowns 0.90 / 0.89, unknowns 0.81 / 0.83; known prediction agreement 81% / 79%.
Reading: ACC is carried by direction (swapping r leaves ACC unchanged to 0.01 pp), AUROC by magnitude; ideal component
decoupling reaches FILTERED ACC and ALL AUROC in one feature. Its ceiling equals the VRDD two-branch outcome (cls ACC from
F + energy from A), so a single-branch version could match VRDD at lower cost but this oracle gives no evidence it beats
VRDD. Oracle uses r_A of the full ALL branch; a norm-only loss need not reproduce r_A.

## 2026-11-23 — d28 held-out check of the magnitude mechanism (CPU, 3060 seed 1, PO_LR|PO_LR_ALL; diag/d28_heldout_mechanism.py)
Predictions fixed before running: P1 gain_unit < 0.5*gain_energy; P2 norm-AUROC ALL-FILTERED >= +10; P3 oracle r_A*u_F
ACC within 0.10 of F and AUROC >= ALL - 0.5. Held-out counts: P1 0/5, P2 4/5, P3 3/5.
Energy gain / direction-only gain: textures 2.57/1.53, iNat 1.50/2.93, SUN 3.23/5.09, SSB-Hard -1.41/0.52, NINCO 2.38/1.70
(Places 6.69/1.57). Norm AUROC F->A: 57->78, 87->97, 71->93, 44->49, 41->60. Oracle r_A*u_F AUROC vs ALL: textures
87.99/87.85, iNat 98.77/98.66, SUN 96.17/95.95, SSB 63.55/65.42, NINCO 80.66/81.47; its ACC equals FILTERED on all 6.
Correction of d26 reading: "~80% of the gain is magnitude" holds on Places365 only. On held-out streams ALL improves both
direction and magnitude separation (direction-only gain is even larger on iNat/SUN). What generalises: ACC is carried by
direction (6/6), the norm becomes informative under ALL (5/6 incl. Places), and "FILTERED direction + ALL magnitude"
reaches ALL-level AUROC on 4/6 streams (fails NINCO by 0.8; SSB-Hard where ALL itself loses AUROC).

## 2026-11-23 — d29 seed stability of the magnitude/direction read-outs (CPU, 3060, seeds 1-3; diag/d29_seed_stability.py)
Definitions identical to d28; labels/order of every run checked equal to the P1 lists. Code/math check of the ACC swap:
logits = head(norm(x)[:,0]) (pool token, fc_norm Identity, head_drop 0); W,b bitwise equal to the checkpoint; rank W 768
(exact recovery, max reconstruction error 1.4e-3 from fp16 logits); |b| <= 0.035, median top1-top2 margin 1.33, so
argmax(r W u + b) = argmax(W u + b/r) changes only at near-ties: 25-46 flips of 74,880 knowns per seed x stream (<= 0.06%).
STABLE (all seeds): ACC carried by direction (|dACC swap| <= 0.01, 18/18); unknown norms shrink relative to knowns under
ALL (ratio_u < ratio_k 18/18; SSB-Hard 0.93-0.94 vs 0.96-0.97 only); ALL energy-AUROC gain > 0 on the five far-OOD
streams 15/15 (SSB-Hard 1/3); oracle r_A*u_F >= ALL - 0.5 on Places, Textures, iNat, SUN 12/12.
STREAM-SPECIFIC: magnitude-removed gain < half of the energy gain on Places 3/3, Textures 1/3, iNat 0/3, SUN 0/3, NINCO 0/3
(direction-only gain exceeds the energy gain on iNat/SUN); oracle fails on NINCO (-0.81..-1.08) and SSB-Hard (-1.87..-2.26)
in every seed. Unit-energy removal is not an additive decomposition (non-additive on iNat/SUN): no causal attribution.
Note for any dev screen: Places365 is the stream most favourable to a magnitude hypothesis -> dev results would be
optimistically biased; SSB-Hard (also dev) is where the mechanism is absent.

## 2026-11-23 — d30 can feature calibration replace the detection-prompt update? (CPU, 3060, seeds 1-3; diag/d30_calibration.py)
Label-free causal calibrators on PO_LR (FILTERED) features; share of the PO_LR_ALL energy-AUROC gain recovered
(far-OOD streams, 3 seeds): K1 per-batch closed-form moment alignment to DOCO train_info 0.19-0.48; K2 same with causal
EMA(0.9) 0.32-0.75 (Places 0.32-0.38, Textures 0.54-0.72, iNat 0.35-0.40, SUN 0.43-0.48, NINCO 0.71-0.75), dACC
-0.03..+0.10; K3 magnitude-only of K1 0.17-0.54 (similar to K1); K4 per-batch norm standardisation to source-bank norm
stats NEGATIVE (-0.25..-0.75). Ceiling K5 (ridge log(r_A/r_F) ~ u_F fitted on Places s1 d0-7; needs the ALL branch):
in-sample R2 0.64, other streams R2 -0.08..0.46, recovered share >1 on Places but negative on Textures/iNat/NINCO ->
the ALL norm change is not a stream-invariant linear function of FILTERED directions. SSB-Hard gain ~0: shares undefined.
Pre-stated categories: none met cleanly (calibration < 75%; K5 not transferable; K2 > 50% on Textures/NINCO).
Reading: training-free output calibration reproduces roughly one third to three quarters of the detection gain,
stream-dependent, at no ACC cost; the remainder needs adaptation inside the network. K2 (FILTERED + EMA moment calibration,
~zero cost) becomes a mandatory baseline for VRDD and for any single-prompt norm-loss method.

## 2026-11-23 — d31 VRDD vs FILTERED+K2 (CPU, 3060, seeds 1-3; diag/d31_vrdd_vs_k2.py)
H (mean of 3 seeds) F / F+K2 / VRDD: Places 72.78/73.73/75.18 (dH VRDD-K2 +1.46, sd 0.20, 42/45 units up); Textures
74.36/75.07/75.44 (+0.37, 31/45); iNat 78.73/78.92/79.18 (+0.26, 41/45); SUN 77.05/77.64/78.25 (+0.61, 44/45);
NINCO 72.13/72.88/73.11 (+0.22, 32/45); SSB-Hard 66.61/67.60/66.30 (-1.31, 5/45).
Pre-stated rule (dev dH >= +1.0 and > 0 on >= 3/4 IN-C test streams): PASSES (dev +1.46, test 4/4).
Effect size: K2 alone (zero extra cost) gives +0.19..+0.94 H over F; the second adapted branch adds only +0.22..+0.61 H
on the test streams for ~+1.1x DOCO compute, and loses 1.31 H to K2 on SSB-Hard. Share of VRDD's H gain over F already
obtained by K2: Places 39%, Textures 67%, iNat 42%, SUN 49%, NINCO 78%. The rule used is sign-only and weak; Places is the
stream VRDD was developed on (optimistic). Comparison is on the same 3060 outputs (paired), single machine.

## 2026-11-23 — d32 VRDD+K2 and label-free predictors of when ALL beats K2 (CPU, 3060, seeds 1-3; diag/d32_vrddk2_predictors.py)
Part 1 H (mean 3 seeds) F+K2 | VRDD | V+K2a (ACC F, AUROC K2(A)) | V+K2b (ACC K2(F), AUROC K2(A)): Places 73.73|75.18|75.22|75.28;
Textures 75.07|75.44|75.51|75.52; iNat 78.92|79.18|79.19|79.21; SUN 77.64|78.25|78.26|78.29; NINCO 72.88|73.11|73.37|73.40;
SSB-Hard 67.60|66.30|66.93|66.97. K2 on the ALL branch adds +0.03..+0.29 H (SSB +0.67) over VRDD; V+K2b - F+K2 =
+1.55 / +0.45 / +0.29 / +0.65 / +0.52 on Places/Tex/iNat/SUN/NINCO, -0.63 on SSB-Hard.
Part 2 (270 units, predictors fixed before running; target D = AUROC(A) - AUROC(K2(F))): only s2 (energy bimodality,
Ashman D under A minus under K2(F)) meets the pre-stated usefulness rule: rho dev +0.80, held-out +0.55, SSB-Hard 0.00.
Others: ratio +0.21/-0.02, rankcorr +0.34/-0.40, drift +0.18/+0.38, admit +0.39/-0.29, dstd +0.70/+0.13.
Per-domain selection by s2 (threshold 0.255 set on Places only): held-out mean H always-K2 74.42, always-VRDD 74.45,
selected 74.57, oracle 74.77 (37% of the oracle gap); SSB-Hard 67.60 / 66.30 / 66.89 / 67.65 (selected still below K2,
A chosen on 53% of SSB units). Limits: s2 needs the ALL branch to be run (selects the score, saves no compute) and is
computed over a whole domain (not causal within a domain). No statistic computable from the FILTERED branch alone
(s5 admission rate) predicts D.

## 2026-11-23 — Tables 1-2 with K2 rows (CPU, 3060, seeds 1-3; diag/final_tables_k2.py -> FINAL_TABLES_K2.md)
Parity with FINAL_TABLES_VRDD.md: max |diff| 0.000 (DOCO, VRDD-1x, VRDD-2x H per stream).
ImageNet-C mean H: DOCO+P1 72.89, VRDD-1x 73.61, F+K2 74.31, VRDD-2x 74.57, VRDD+K2 74.78. Paired (n=90): F+K2 - DOCO
+1.42 (87/90, 6/6 streams); VRDD+K2 - DOCO +1.89 (88/90); VRDD+K2 - F+K2 +0.47 (75/90, 5/6; SSB-Hard negative).
LAION-C mean H: 30.47 / 32.68 / 33.05 / 33.12 / 33.31. F+K2 - DOCO +2.58 (23/36, 5/6); K2 effect over VRDD-1x +0.37
(36/36); VRDD+K2 - F+K2 +0.25 (22/36, 4/6, Wilcoxon 0.044, sign 0.24). Table 3 (closed-set) via SETUP_5080_CLOSED_K2_PROMPT.md.

## 2026-11-23 — d33 K2 inside the DINOv2 late-fusion system (CPU, 3060, seeds 1-3; dual_backbone/d33_system_k2.py)
Fusion identical to FINAL_SYSTEM (LOGP + ZRUN); K2 on ViT logits only. Parity VRDD+DINO: max |diff| 0.000.
H IN-C test / IN-C all 6 / LAION: DOCO+DINO 78.94/77.07/33.12; DOCO+DINO+K2 79.23/77.39/33.40; F+K2+DINO (~2.04x)
79.57/77.77/34.86; VRDD+DINO 79.64/77.78/35.05; VRDD+DINO+K2 79.74/77.90/35.24.
Paired: VRDD+DINO+K2 - VRDD+DINO H +0.10 (45/60) / +0.13 (73/90) / +0.18 (31/36); VRDD+DINO+K2 - DOCO+DINO+K2 +0.51 /
+0.51 / +1.84; F+K2+DINO - DOCO+DINO +0.63 (58/60) / +0.70 (87/90) / +1.74 (25/36); second branch inside the system
(VRDD+DINO+K2 - F+K2+DINO) +0.17 / +0.13 / +0.38 H (AUROC +0.45 / +0.40 / +3.21). First run crashed on a zero-difference
Wilcoxon (ACC identical by construction); guarded and rerun, numbers unchanged.

## 2026-11-23 — SPRDA dev pilot: NO-GO (PROTOCOL_SPRDA_PILOT, frozen 3ec1993; CPU replay; sprda/SPRDA_RESULT.md)
Places365 / SSB-Hard (dev, 3060, seeds 1-3) H: B0 (F+K2) 73.73 / 67.60; B1 74.11 / 67.78; B2 74.12 / 67.77; B3 74.12 / 67.77;
B3P 74.12 / 67.83. dH Places +0.38..+0.40 (G1 needs +1.0: FAIL); B3 vs best of B1/B2/B3P +0.00 (G5 FAIL); SSB not degraded;
overhead 3-4 ms/batch (<0.3% of DOCO). Adapter correction tiny (norm ratio known 0.996 / unknown 0.988; cos >= 0.993) and
nearly orthogonal to the ALL-branch correction (cos 0.05 / 0.02). Consistent with d30 K5: ALL's change is not a function of
FILTERED features; a feature-only adapter lacks that information. No sweep run (fixed config); structural limit argued,
not experimentally proven for larger capacity.

## 2026-11-23 — d34 intermediate-layer audit FILTERED vs ALL (CPU, dev, seed 1; diag/d34_layer_audit.py)
Saved end-of-domain prompts of PO_LR (F) and PO_LR_ALL (A) applied with SRC to the last 4 batches of 5 domains of Places365
and SSB-Hard; CLS after blocks 3/6/9/12. Sanity vs recorded logits: prediction agreement >= 0.887, max |dlogit| 4.3
(boundary prompt != the per-batch prompt used online) -> approximate probe.
Places (final energy dAUROC A-F on these images +5.93): F->A change is UNIFORM for knowns and unknowns up to block 9
(ratio A/F 1.002/1.002, 1.032/1.031, 0.996/0.996; cos 0.999, 0.980, 0.994 both) and becomes known/unknown-DIFFERENTIAL
only at block 12 (raw residual norm ratio known 0.945 vs unknown 1.180; cos 0.982 vs 0.959). Raw residual-stream norm at
block 12 is anti-informative under A (AUROC 44.8 vs F 77.3) although the post-LN head-input norm becomes informative
(d26): the head-input "magnitude" effect is produced by the final LayerNorm acting on a changed pre-LN direction, not by a
larger/smaller residual. Cross-fitted (label-based, evaluation-only) linear separability is NOT higher for A at any layer
(L12 LN view: F 90.9, A 89.8; direction: 87.2 vs 87.7): ALL does not create more separable features; it makes the frozen
head's energy read the separation. F's head input is linearly separable at ~91 while its energy AUROC is ~82.
SSB-Hard (final dAUROC -0.82): differential change at block 12 small (ratio 0.988/1.012).
Pre-stated rule output: Places dir DISTRIBUTED, norm LATE, comb DISTRIBUTED; SSB dir LATE, norm DISTRIBUTED, comb DISTRIBUTED.
The rule is degenerate here because the A-F separability difference at block 12 is near zero (denominator ~0.5 AUROC);
recorded as uninformative, not as evidence for either reading. Spearman with final dAUROC (n=10) -0.58..+0.31: no signal.

## 2026-11-23 — 5080 F+K2+DINOv2 package (SETUP_5080_FK2D_PROMPT.md, part 1) + generator validated on 3060 data
tables_fk2d.py run on the 3060 outputs (env pointed to local roots) reproduces every known number: Table 1 averages
DOCO+P1 65.26/83.55/72.89, DINOv2-L 62.94/81.17/70.48, F 66.44/83.49/73.61, F+K2 66.49/85.12/74.31, DOCO+DINOv2
70.63/85.61/77.07, F+K2+DINOv2 71.10/86.57/77.77; paired F+K2+DINOv2 - DOCO+DINOv2 +0.70 H (87/90) as d33. New row from
the same run: F+DINOv2 (no K2) 71.02/85.77/77.39. Closed-set cells empty locally (closed outputs live on the 5080).
Layout fixed afterwards to the paper format (T1/T2 per-OOD ACC/AUC + Avg ACC/AUC/H; T3 IN-C/IN-A/IN-R/IN-Sketch/IN-L).
Part 2 (LAION-C Table 2; IN-A/R/Sketch/L closed-set) needs a Linux port; pending the 5080 inventory.

## 2026-11-24 — Mechanism analysis by factor (3060) + pilot C1/C2 (spec PILOT_DIV_GK2.md) — both FAIL dev
mechanism_factors.py (CPU, stored logits; control reproduces Tables 1/2 exactly). IN-C: K2 gain largest on noise (+2.31
AUROC, KW p=8e-4); per-domain mean shift does not predict K2 gain (rho -0.20 IN-C, +0.30 LAION), pre-K2 log(sd/sd_src)
does (rho +0.78 / +0.75); K2 leaves feature correlation unchanged. K2 is ratio-sensitive (dAUROC -0.79 at 10% unknown,
+2.60 at 75%; LAION -3.04..+2.99) while full system - DOCO is stable (+4.84..+5.08 / +4.56..+4.95). Persistent optimizer
gain does not decay with stream position (early +0.48 vs late +0.47 H). LAION: 50/50 DINO fusion is corruption-unstable
(luminance +19.0, geometric +15.6, mosaic -12.1, sticker -7.0, vertical_lines -6.7 H); LAION is therefore no longer a
clean held-out for a fusion-weight method. Report logs/mechanism_factors_3060.md.
Pilot (dev IN-C 90 units, frozen criteria): C1 adaptation-divergence (JS between K2(PO_LR) and K2(PO_LR_ALL)) - standalone
AUROC 66.5 (direction confirmed) but T+DIV - T -1.74 H (0/90) -> FAIL. C2 mixture-gated K2 - at 10% unknown F+GK2 -1.68
AUROC vs K2 -0.79, T+GK2 - T -0.03 H -> FAIL. Held-out LAION reported per spec, no claim: T+DIV - T -0.85; T+GK2 - T +0.04
(p 0.015, negligible; C2 failed dev). Useful side result: T - PACE grows as unknowns get rarer (IN-C +0.50/+0.33/+0.13/0.00
H at 10/25/50/75%, LAION +0.77/+0.62/+0.38/+0.23). Logs pilot_div_gk2_{dev,laion}.md.

## 2026-11-24 — Pilot C3 adaptive DINOv2 fusion weights (spec PILOT_AW.md + A1: TRIADE only) — FAIL dev
T+AW - T -0.41 H at 50% unknown (10/90), harmed domains (glass_blur, elastic) -1.03, all ratios negative (-0.66..-0.36).
Cause: the inverse-entropy class weight favours the frozen DINOv2 everywhere (w_DINO 0.54-0.67) because DINO is more
confident but less accurate (62.9 vs 66.5 ACC): confidence is not reliability here; ACC -0.71. Otsu detection weight
stays at 0.50 +- 0.01 (no effect, PACE+AWdet - PACE 0.00). LAION not run (spec: only for a dev-passing base).
Three label-free post-hoc mechanisms on top of TRIADE (C1 divergence, C2 gated K2, C3 adaptive fusion) failed dev; the
post-hoc layer over fixed logits looks saturated. Log logs/pilot_aw_dev.md.

## 2026-11-25 — CK2 identification (spec PILOT_CK2_ID.md, TRIADE) — NO-GO; class-conditional K2 line closed
Clean pairing: 4,992 ImageNet val originals of the IN-C knowns through the source ViT-B (clean top-1 84.3%); residual
d = f_K2 - f_clean. Q1: between-class share eta2 0.27-0.32 vs permuted null 0.194 (95% 0.194) -> 15/15 corruptions
significant (a passes): the residual IS class-dependent. But with ~5 knowns per class per domain the per-class
deviation is mostly noise (whisker: true-label boxes only slightly above the null boxes; ||mean_c - mean|| ~4x the
global residual in both). Q2 oracle (true labels, non-causal): on T, O-class - O-global -0.99 H (13/90, AUROC -2.62),
O-group16 - O-global +0.05 (65/90) -> (b) fails -> NO-GO. Even the oracle global residual hurts (O-global - base
-0.19 H, AUROC -0.47): pulling features toward their clean source version removes detection signal. Same message as
A1 below: K2's gain is not "more accurate known features". Log logs/pilot_ck2_id.md, figure logs/ck2_whisker.png.

## 2026-11-25 — PACE ablations A1 (K2 moment population) + A3 (unknown composition), spec PILOT_PACE_ABL.md — 3060
A1 (PACE config, 90 units): K-all 77.77 H; routed-known 77.63 (-0.14, 12/90), size-matched random 77.77, routed-unknown
77.80, true-known ORACLE 76.75 (-1.02, 3/90; AUROC -2.33). Verdict REFUTED: global K2 suffices, population separation is
not needed. K2 is a detection mechanism (dACC +0.08, dAUROC +0.79 vs no K2) whose gain comes from the unknowns inside the
batch moments: moments of the true knowns are the most accurate (lowest e_mu) yet the worst for H. A3 (F trajectory fixed
at r=0.5): K2 - none dH -0.19 / +0.06 / +0.39 / +0.61 / +0.71 at r = 0.10 / 0.25 / 0.50 / 0.75 / 0.90 -> composition-
sensitive at r=0.10 (replicates mechanism_factors). Paper: describe K2 as transductive mixed-batch standardisation; low
unknown ratio is a stated limitation. Run reproduced byte-identically (md) on rerun. Logs logs/pilot_pace_abl.{md,json}.
A2 (optimizer x lr) moved to the 5080 (E3 of Part 5).

## 2026-11-26 — AGR identification (spec PILOT_AGR_ID.md, TRIADE agreement-gated class arbitration) — NO-GO
Base reproduces config T (ACC 71.10, H 77.90). Q1: branches PO_LR / PO_LR_ALL disagree on 21.4% of knowns (stable over
seeds); agree stratum ACC V 75.9 vs D 70.4, disagree stratum V 31.7 vs D 35.5 vs equal fusion 44.3 (union 51.1) -> (a)
passes. Q2: two-weight grid (w_agree, w_disagree) in {0..1}^2: the optimum is (0.5, 0.5) = TRIADE itself; every
departure lowers H (e.g. (0.5, 0.75) 77.61, (0.75, 0.5) 77.63) -> (b) fails -> NO-GO. Equal log-probability averaging
already exploits the complementarity in both strata; the union headroom (82.4 / 51.1) needs a per-sample "who is right"
signal that neither confidence (C3) nor branch agreement provides. Disagreement as unknown indicator AUROC 64.1 (weak).
Fifth failed post-hoc layer on fixed logits (C1, C2, C3, CK2, AGR): post-hoc TRIADE enhancement is saturated.
Log logs/pilot_agr_id.{md,json}.

## 2026-11-26 — DET3 identification (spec PILOT_DET3_ID.md, three-source detection score for TRIADE) — NO-GO (dev)
IN-C dev, 90 units, ACC fixed 71.10: T2 (TRIADE) AUROC 86.97 / H 77.90; P2 (PACE score) 86.57 / 77.77; DET3
Z(V)+Z(A)+Z(D) 87.63 / 78.17; VA 86.90 / 77.82. DET3 - T2 +0.66 AUROC, +0.26 H, 75/90 wins (p 2e-12), positive on all six
streams (places +0.04 .. ssb_hard +0.43). Criterion >= +0.30 H with >= 60/90: wins pass, mean misses by 0.04 -> NO-GO
under the frozen rule (threshold not moved; LAION confirmation not run). Descriptive: consistent but small; z-energy
correlation V-A 0.855 (the two ViT branches are largely redundant), V-D 0.638, A-D 0.681. Log logs/pilot_det3_dev.{md,json}.

## 2026-11-26 — d35 known-sample failure anatomy LAION-C vs IN-C (CPU, 3060, descriptive) + DINOv2 collapse finding
IN-C: 68% knowns admitted (fused ACC 82.7) vs 32% rejected (46.4); both-wrong 24.3%, of which 57% have the true class in
the fused top-5 (near misses). LAION-C: only 45% admitted; rejected ACC 17.1; both-wrong 67.2%, of which only 18.7% in
top-5; fused median true-class rank 10, rank > 100 for 28% (DINO 46%): mostly ABSENT knowledge, not near misses, so
re-ranking / prompt refinement cannot recover most of it. Corruption-specific fusion failure: DINOv2 collapses on
mosaic (ACC 0.9) and sticker (0.08) and is weak on vertical_lines (6.3); the fixed 50/50 fusion then drags F down
(mosaic F 22.5 -> fused 12.8, vertical 28.7 -> 23.6, sticker 4.1 -> 0.25), while DINO rescues luminance (65.0 vs F 44.0)
and geometric_shapes (15.4 vs 6.3; F < DOCO there). Label-free signal (seed 1, 3 streams, quick check): per-batch
effective number of predicted classes, DINO / ViT ratio: IN-C 0.69-0.95; LAION mosaic 0.07, sticker 0.02, vertical 0.30,
geometric 0.26, glitched 0.55, luminance 0.77. Caveat: found by looking at LAION intensity 3 -> any fix must be confirmed
on untouched data (LAION-C intensity 1 exists locally: D:/datasets/DOCO/*-L-6k/*/intensity_level_1).
Log logs/d35_laion_cls_diag.md.

## 2026-12-02 — CK2 granularity sweep (spec PILOT_CK2_KSWEEP.md, descriptive) — no k beats global K2
Gate PASS (base / O-global / O-group16 / O-class reproduce pilot_ck2_id.md exactly). Oracle residual per k-means group of
head rows, k = 1..1000, 90 units. T (TRIADE+DINOv2+K2): dH vs base -0.19 (k 1), -0.13 (k 8), -0.12 (k 32, best,
29/90), -0.14 (k 128), -0.24 (k 256), -1.18 (k 1000). Clear trade-off: dACC rises monotonically with k up to 256
(+0.01 -> +0.40; TK +0.03 -> +0.52) while dAUROC falls (-0.47 -> -1.23; TK -0.87 -> -2.90); H flat below k 64, then
drops. Even with true labels no granularity beats global K2 on H; the k = 16 of PILOT_CK2_ID was not an unlucky
choice. Log logs/ck2_k_sweep.{md,json}, figure logs/fig_ck2_k_sweep.pdf.

## 2026-12-02 — CCMA stage 0 (spec PILOT_CCMA.md): oracle ceiling — GO
Composition-controlled moment alignment: K2 batch moments from weighted samples so that the unknown share of the
weights equals q* (q* = pbar gives K2). Oracle weights (true labels), A3 protocol, 90 units; gate PASS (none / K-all
reproduce pilot_pace_abl.json). PACE, A* = q* 1.00, kappa 0, joint: dH vs K-all +1.75 / +1.08 / +0.60 / +0.30 / +0.16 at
r 0.10 / 0.25 / 0.50 / 0.75 / 0.90 (81, 81, 81, 78, 75 / 90 wins); dAUROC +3.99 at r 0.10; ACC unchanged (det-only arm
within 0.08 H of joint, 89-90/90 wins). The gain is largest exactly where K2 fails (r 0.10: K2 - none -0.19, CCMA
oracle - none +1.56). Monotone in q* at every r; shrinkage kappa 32 slightly worse everywhere. q* < realised stream
share (e.g. q* 0.5 at r 0.9) hurts. Stage 1 (label-free GMM posterior, w_max 5) launched as frozen.
Log logs/ccma_stage0.{md,json}, figure logs/fig_ccma_stage0.pdf.

## 2026-12-02 — CCMA stage 1 (spec PILOT_CCMA.md): label-free — NO-GO
A* from stage 0 (q* 1, kappa 0, joint), p_i = GMM posterior (larger-mean component) on a FIFO of 512 u = -lse(V
calibrated with the state before the batch), w_max 5; 6 parallel stream processes, gate PASS. PACE dH vs K-all:
+0.01 / +0.02 / -0.22 / -0.47 / -0.64 at r 0.10 / 0.25 / 0.50 / 0.75 / 0.90 (r 0.50 39/90 wins); vs permuted control at
r 0.50 -0.18 (42/90). (a) fail, (b) pass, (c) fail -> NO-GO; K2 stays the PACE calibration. FK worse (-0.55 at r 0.50).
Key diagnostic: the label-free weights reach a HIGHER unknown share than the oracle q* 0.75 arm (0.82 vs 0.75 at
r 0.50; p AUROC ~78) yet lose -0.22 H where the oracle gains +0.34. Composition is not the only variable: samples chosen
BY the detection score are a score-biased subset (same lesson as routed P2/P3 in E4), whereas oracle draws are random
within each label group. Any further variant needs a selection signal independent of the score it calibrates (new
frozen spec; not run). Log logs/ccma_stage1.{md,json}.

## 2026-12-02 — K2 oracle mechanism (spec PILOT_K2_MECH.md, descriptive): the MEAN carries the unknown-population gain
Gate PASS. N 32 oracle populations, mu and sd sourced separately, 90 units. FK dH vs K-all: UN-both +0.93, UN-mu +0.78
(85/90), UN-sd +0.20; KN-both -1.84, KN-mu -1.27, KN-sd -0.38; RND all ~0 (N 32 vs 64 is irrelevant). PACE: UN-mu +0.48
of UN-both +0.60. Reading (pre-stated): UN -> "mean carries it"; KN -> both/interaction (mean 69%).
Consequence: replacing the batch mean by the unknown mean is m' = m + Delta, i.e. K'(f) = K(f) - sd_src * Delta / s for
every sample, i.e. ONE constant feature translation = one per-class logit offset c = -W (sd_src * Delta / s). Energy view
(FK): UN-mu lowers unknown lse (7.84 -> 7.77) and tightens it, d' 1.77 -> 1.94; CLS-norm gap known - unknown 3.06 -> 4.09
(consistent with d26: detection gain is mostly CLS magnitude). Centering on the unknowns puts them at the reference
point and displaces the knowns. Point 3 (cross-dimension covariance) not pursued: scale share ~20%.
Label-free target is therefore a single vector (unknown centroid / known-unknown mean direction), not per-sample weights.
Log logs/k2_mech.{md,json}.

## 2026-12-02 — UDIR (spec PILOT_UDIR.md): label-free unknown-mean recentring by DINOv2 energy -> NO-GO
Gate PASS. mu from a selected subset, sd from the whole batch, A3 ratios, 90 units. PACE D32 (primary) dH vs K-all:
r 0.10 +0.05, 0.25 +0.12, 0.50 +0.11 (73/90; rule needs +0.30), 0.75 -0.01, 0.90 -0.08. (a) fail, (b) pass, (c) pass
(D32 - R32 +0.11, 74/90) -> NO-GO; K2 stays. Oracle O-UN32: +1.39 / +0.87 / +0.48 / +0.23 / +0.12 (PACE).
FK D32: +0.16 / +0.29 / +0.24 / +0.04 / -0.10. V32 (raw ViT energy) ~ D32 -> independence of the selector is not the
bottleneck. Key reading: at r 0.90 D32 has 97% unknown purity yet -0.08 vs oracle +0.12; at r 0.75 91% purity -> 0.
The top-energy unknowns are the FARTHEST ones; their mean is not the unknown centroid. Purity is not enough, the
selected set must be representative of the unknown population. The gain is real but small (+0.1 H, consistent wins)
at r <= 0.5 and turns negative at high r. Log logs/udir.{md,json}.

## 2026-12-04 — CALPOP (spec PILOT_CALPOP.md, theory note CALPOP_THEORY_AND_SCOPE.md): composition-balanced K2 -> NO-GO
Gate PASS (none / K-all at every r, K-rk / K-ru / K-orc at r 0.50 reproduce pilot_pace_abl.json). 3060 replay only.
PACE BAL-0.5 dH vs K-all: +0.01 (58/90) / +0.02 / +0.00 / +0.00 / +0.02 at r 0.10 / 0.25 / 0.50 / 0.75 / 0.90.
(a) fail (+0.30 needed at r 0.10), (b) pass, (c) pass -> NO-GO; K2 stays. Every BAL-l is within |dH| <= 0.11 (PACE and
FK) at every r: the balanced operator is essentially K2. Oracle K-unk (all true unknowns): +1.77 / +1.08 / +0.60 / +0.30 /
+0.16 (PACE, 75-81/90), K-orc -0.37 ... -2.21: the composition ordering holds for ORACLE populations.
Why the label-free arms cannot use it: (1) routing barely separates composition. Unknown share of R / U = 0.05 / 0.21 at
r 0.10 and 0.78 / 0.95 at r 0.90, so pi_eff = l pi_R + (1-l) pi_U stays within ~0.1 of the batch for every l (BAL-0.5:
0.87 vs 0.90 at r 0.10). (2) Even the shift that exists does not act like composition: linear interpolation between
K-unk / K-all / K-orc predicts K-rk -0.20 ... -0.42 and K-ru +0.08 ... +0.27; observed K-rk -0.01 ... -0.14 (~1/3) and
K-ru -0.08 ... +0.03 (~0 or reversed). Score-selected subsets are not random draws within their label group, the same
lesson as CCMA stage 1 and UDIR. The mixture identity is exact but describes oracle draws only.
Theory-note prediction 2 (BAL-0.5 hurts at r 0.90) REFUTED (+0.02, 54/90): it assumed precise routing; lambda weights
R vs U, not known vs unknown, and with pi_R 0.22 the shift toward known is only 0.03.
Probe: s(mu_src) = lse(W mu_src + b) = 6.891 lies below EVERY sample in every arm (fraction above = 1.000 throughout), so
the "unknowns pushed into the flat-logit region at mu_src" hypothesis is not supported. What moves is the KNOWN score:
K-unk raises mean s known 8.62 -> 10.95 at r 0.10 while unknown changes 7.88 -> 8.43 (consistent with K2_MECH: centring
on unknowns displaces the knowns outward). Log logs/calpop.{md,json}.

## 2026-12-05 — SM12 ML-late harness (PROTOCOL_SM12_MLLATE.md, frozen 1249b21): ready, no GPU run
run_sm12.py generated from run_sm11.py by make_run_sm12.py (10 asserted replacements; arms PO_LR_MLL3 = CLS layers
10-12, PO_LR_MLL2 = 11-12, PO_LR optimizer and lr x 6.5, persistent AdamW state, per-layer loss terms logged; ML / PO_ML
unchanged). run_sm_linux allowlists run_sm12. sm12_unit_test.py (CPU, pinned ViT-B, native loss, real src_stats_ml.pt)
ALL PASS: M0 generated file == generator output; M1 (gate T1) layer set {12} == PO_LR bitwise over 3 refine steps
(outputs, losses, prompt grads, prompts, AdamW state; max diff 0); M2 (gate T2) per-layer loop == forward_features and
layers_cls_features_with_prompts bitwise; M3 MLL3 loss == hand mean of the 3 terms + 0.5 L_reg (grad diff 0), NaN
source rows of excluded layers do not leak; M4 bootstrap native (lr 0.1), refine lr 0.65; M5 ML identical to run_sm11.
3060 src_stats_ml.pt sha256 2fb04f78cf31a8c5822e6608c61076220d659a3891025403f504b6a3487c726e (gate T3: 5080 copy must
match). Observed on a random batch: layer terms 22.0 / 34.6 / 59.4 (L10 / L11 / L12), i.e. the native layer-12 term
gets 1/3 of the stat weight, as frozen (same averaging as ML). Screen waits for PART 10 GPU work + user authorisation.
- 2026-12-05 SM12 5080 package: PART12_5080_SM12_MLLATE_PROMPT.md (amendment A12 before any number; GPU only after PART 10),
  sm12_screen.sh (re-checks T3 sha, waits for a free GPU, MLL3 then MLL2, then verdict), sm12_analyze.py (F / F+K2 / PACE per
  arm via the tables_part2 code path; gate: PO_LR PACE rows == tables_part2.stream_seed 'F+K2+DINOv2'). Dry run on 3060
  runs (stand-in arms PO_LR_ALL / PO_LR): gate max diff 0.0; PO_LR vs itself dH 0 -> a fails as it should; PO_LR_ALL
  dACC -2.66. sm12_unit_test re-run ALL PASS (env SM12_SRC_ML / SM12_CKPT for the 5080).
- 2026-12-08 SM12 relabelled: amendment A11 / PART 11 (0e34510) -> A12 / PART 12; prompt renamed PART12_5080_SM12_MLLATE_PROMPT.md.
  Reason: A11 / PART 11 now names the online ratio-sensitivity plan (4c36a9b). Label only; SM12 content, gates and pre-registration order unchanged.

## 2026-12-09 — SM13 / SM14 frozen (TRIADE enhancement at adaptation time), no number yet
- SM13 (PROTOCOL_SM13_TRIADE_MLL2.md, fa7e507): PO_LR_MLL2 (SM12 PASS) as TRIADE's class branch; stage 1 CPU screen on the
  5080 Places365 seed-1 logits, GO dH >= +0.30 with >= 10/15 wins; stage 2 GPU confirmation pre-authorised on GO.
- SM14 (PROTOCOL_SM14_DACL.md): DINOv2-anchored complementarity loss for TRIADE's detection branch A:
  L_A = L_DOCO + lambda * rho_B(r_A, r_V)^2, r = batch energy residual after regressing out the frozen DINOv2 energy;
  whole batch, no score-selected subset (CCMA / UDIR / CALPOP lesson); targets the V-A redundancy (z-energy r 0.855, DET3).
  lambda 1 / 10 (+ 0 as bitwise gate arm). Harness run_sm14.py from run_sm12.py (8 asserted replacements), sm14_dacl.py,
  sm14_unit_test.py 16/16 PASS (CPU, 3060). GPU screen Places365 seed 1 only after SM13 stage 2; GO dH >= +0.30,
  >= 10/15 wins, no domain < -1.00.

## 2026-12-09 — DSA stage 0 (PILOT_DSA0.md, frozen 2d1f175): NO-GO; full-space recolouring found as a lead
3060 IN-C logits, identification only; base T ACC 71.10 (= CK2 / DET3 base). Q0: neighbour directions are not
low-dimensional (top-32 energy 0.118 vs dimension share 0.042). Q1: corruption damage share in S32 0.051-0.055 (~dimension
share); variance in S32 INFLATES (ratio 0.96-1.37), more than outside S (0.97-1.13), and the in/out ratio tracks the ACC loss
(Spearman +0.94 over 15 corruptions): the shrinkage hypothesis is wrong, blur = spread. Q2 on T: O-DSA32 +0.00 (48/90),
O-DSA32 - O-RND32 0.00, MIX-DSA32 +0.00 -> (a) fail, (b) fail, (c) pass -> NO-GO; DSA closed. All 16/32/64, diagonal,
random and W-PC subspace arms are within +-0.04. Descriptive arm O-FULL (full 768-d covariance recolouring of the class
feature to the clean source, knowns-only whole-domain statistics, oracle population): TK +1.45 ACC (90/90), T +0.78 ACC
(90/90), dH +0.48. The gain needs the whole space (cross-dimension covariance), not a head-derived subspace; whether it
survives a label-free population and causal estimation is untested (not a pre-registered question here).

## 2026-12-09 — DIAG_DRIFTSEP (spec PILOT_DRIFTSEP.md, frozen 3992450; descriptive, CPU, 3060, identification only)
Seed 1 (90 units), cos of method feature to the clean-source feature of the same image: V 0.691 > K2(V) 0.687 > DOCO†
0.680 > A 0.646 (CKA and clean-prediction agreement same order); ACC V 66.54, DOCO† 65.57, A 63.35. V dominates DOCO† on
both axes (no stability-plasticity trade-off for the persistent step-matched update); A is worse on both, at every domain
index (gap largest at domain 4 glass_blur, 0.086) but the gap does not grow along the stream (no accumulating drift).
Q1: R_cls = tr(Sw)/tr(Sb) above the clean source (0.729) in 87-90/90 units for every method (1.15-1.20). Q2: R_cls vs ACC
Spearman -0.92..-0.955; R_cls/R_clean vs ACC loss +0.954 -> replicates the DSA variance finding with a scale-free metric.
Q3 AGAINST expectation: K2 lowers the feature-space known-unknown Fisher separation S_ku (K2(V)-V -0.0057, 0/270; K2(A)-A
-0.0020, 1/270), and DOCO† has the highest S_ku but the lowest AUROC -> centroid separation in feature space does not
explain energy AUROC; K2 and the ALL branch act through the head (energy / norm), in line with Remark rem:mixture caveats.
S_ku is therefore not a paper metric. K2 leaves R_cls essentially unchanged (+0.004). Paper use: rerun on 5080 outputs;
candidate figure = (a) stability vs plasticity, (c) R_cls vs ACC. Log logs/diag_driftsep.{md,json,png}.
Draft paper text: paper_icip/sec_theory_k2.tex (Proposition mixture identity, verified numerically; Remarks mechanism and
complexity 2BCd MAC, < 0.01% of a ViT-B forward).

## 2026-12-09 — FCR stage 0b (spec PILOT_FCR0.md, frozen ea441b4; CPU, 3060, seed 1, 90 units) — NO-GO
Base T ACC 71.16 / AUROC 86.90 / H 77.91. O-FULL (oracle known population, whole domain) dACC +0.76 (90/90), dH +0.46;
MIX-FULL (all samples, whole domain, label-free but non-causal) dACC +0.82 (88/90), dH +0.51 -> the label-free population
is NOT the problem. MIX-EMA (causal: batch-64 covariance, EMA 0.9, shrinkage 0.1; decision arm) dACC +0.10 (51/90),
dH +0.05 -> fails (a) >= +0.40 / 60 and (b) >= +0.25 -> NO-GO; the causal 768x768 estimate is the bottleneck for ACC.
Descriptive, not decided: MIX-EMA-VA (same causal estimator also on branch A, score from recoloured A) AUROC 86.90 -> 89.62
(+2.72), H +1.29. Caveat: the target covariance came from the clean versions of the same test knowns (proxy); a real
method must use source-train statistics. Next: stage 0c (detection side, train-image target, diagonal control), frozen
before running. C3 (corruption-covariance consistency) not started.

## 2026-12-09 — FCR stage 0c (spec PILOT_FCR0C.md, frozen 6d28f3a; CPU, 3060, seed 1, 90 units) — NO-GO (wins)
Parity: base 71.16 / 86.90, A-VALCLEAN AUROC 89.62 = 0b MIX-EMA-VA (pass). Source-train target (30k ImageNet-train CLS):
A-TRAIN dAUROC +2.18 (57/90, p 1.3e-6), dH +1.01; diagonal control A-DIAG-TRAIN -0.02 (full - diag +2.21) -> the gain is
entirely off-diagonal (K2 already does the diagonal). Leak reference A-VALCLEAN +2.72 (63/90): leak accounts for ~0.5.
Rule: (a) needs >= 60/90 -> fail at 57/90; (b) pass; (c) pass -> NO-GO (threshold not moved). Per stream A-TRAIN dAUROC:
ssb_hard +8.32, ninco +3.62, textures +1.92, places +0.36, inaturalist -0.44, sun -0.69 -> large on near-OOD / weak-detection
streams, slightly harmful on two far-OOD streams. Per the frozen spec the FCR line is closed; any near-OOD follow-up would be
a new hypothesis formed after seeing these per-stream numbers and needs untouched data (seeds 2-3 + LAION-C) to be credible.
