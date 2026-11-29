# PACE methodology-to-implementation fidelity audit (read-only, 2026-11-27)

Scope: the manuscript draft "III. Proposed Method" vs the code that produced the reported PACE numbers. No code was changed
and no GPU run was started. Line numbers refer to the working tree at commit 5b302c0.

## 0. Which code produced the reported numbers (provenance)

| Component | Producing code | Mode |
|---|---|---|
| DOCO backbone, routing, loss, prompt | `imagenet/method/doco.py`, `imagenet/method/vpt.py` (upstream, unmodified) | GPU, online |
| Target transform (P1) | `research_integration/preprocessing_table1/runtime.py:37-61`: `CenterCrop(224)+ToTensor+Normalize(0.5,0.5)` | GPU, online |
| F (persistent AdamW, γ) | `research_integration/strong_method/run_sm8.py:57,65-84,114-125` (arm `PO_LR`); 5080: `port_5080/run_sm_linux.py` with `VRDD_HARNESS=run_sm8` | GPU, online; logits stored fp16 in `outputs.npz` |
| DINOv2 | `shared_trunk/prompt_dino.py:29-46` (load), `port_5080/dino_list_infer.py` (+ `shared_trunk/run_st.py:68-71` transform) | GPU, offline cache of logits |
| K2 | `strong_method/diag/final_tables_k2.py:38-50` (class `K2`) | **CPU replay** on stored logits |
| LOGP, ZRUN | `port_5080/tables_part2.py:76-121` (`stream_seed`, row `F+K2+DINOv2`), helpers `dual_backbone/final_system.py:32-60` | **CPU replay** |
| Paper tables | `paper_tables/make_paper_tables_pace.py` ← `TABLES_PART2_5080.md` (5080 a32e7e9), Table III ← `TABLES_PART3_5080.md` (ca12917) | — |

There is one PACE version. `research_integration/pace/pace.py` is an explanatory online re-statement (its own header says
it is not parity-tested and not the table code). Because K2, LOGP and ZRUN never feed back into routing, loss or
optimizer, the CPU replay is mathematically the online algorithm. The only replay artefact is that features are
reconstructed from fp16 logits; the 5080 E0 audit measured a reconstruction error of 8.5e-7, ACC −0.02, and 99.96% identical
predictions. Part 5 E1/E2 recomputed every Table I/II cell with max |diff| 0.0000.

## 1. Claim-by-claim table

| ID | Manuscript claim | Actual implementation | Evidence | Status | Required correction |
|---|---|---|---|---|---|
| 1 | Unlabeled continual stream of known + unknown samples | 5,000 IN-C known + 5,000 OOD per domain, shuffled together, `drop_last` → 156 batches × 64 = 9,984; 15 domains in sequence; labels only used by the evaluator | `imagenet/octta_data.py:139-154,313-325`; `DOCO_PROTOCOL_AUDIT.md` §1 | VERIFIED | State 9,984 evaluated samples per domain (4,992 + 4,992) |
| 2 | Encoder and head frozen | Only `model.prompts` is passed to AdamW | `doco.py:63-64`; `run_sm8.py:72` | VERIFIED | — |
| 3 | "Exactly one adaptive visual prompt" | One prompt **tensor** of 8 tokens × 768 (`DOCO_PROMPT_NUM 8`), Xavier-uniform init, inserted after CLS at the input | `vpt.py:22-35`; `cfgs/ood_doco.yaml` | PARTIAL | Say "a set of L = 8 learnable prompt tokens" |
| 4 | Prompt kept across batches/domains | The optimized prompt is reloaded each batch from a saved copy updated as p_saved ← 0.001·p_saved + 0.999·p_new (α = 0.999 weights the **new** value); kept across the 15 domains; reset only at stream start (`reset()`) | `doco.py:60-79,170,355-363`; `run_sm8.py:261-303` | PARTIAL | Mention the saved-prompt EMA (α = 0.999, adopted from DOCO) |
| 5 | P_adapt = routed known candidates; FIFO samples? | Optimization uses **only the current batch's routed-ID samples**. The FIFO (maxlen 512) stores **OOD scores**, not samples; it only sets the KMeans(2) threshold | `doco.py:51,102-122,124-160,167-196` | MISMATCH if FIFO samples are implied; VERIFIED for current routed-ID | Write P_adapt(t) = B̂_t^ID ⊂ B_t; the FIFO is a score memory for routing |
| 6 | No-candidate behaviour | Adaptation only if \|B̂^ID\| > 1 (`min_samples_for_adapt = 1`); otherwise inference only | `doco.py:36,276-290` | UNSTATED | Add one sentence |
| 7 | (p_t, ω_t) = AdamW^(K)(…; L, γη) | Bootstrap: first batch with \|B̂^ID\| > 1 → prompt re-initialised, **50** AdamW steps at **η = 0.1**, fresh state. Refine: **K = 1** step per batch at **γη = 0.65**, AdamW state (step, exp_avg, exp_avg_sq) carried over from the previous batch (including the bootstrap's 50 steps) and across domains; reset at stream start | `doco.py:198-231,167-196`; `run_sm8.py:65-84,122-125,285-303,345` | PARTIAL | Distinguish bootstrap (K = 50, η, fresh) from refine (K = 1, γη, carried state) |
| 8 | AdamW hyperparameters | `torch.optim.AdamW([p], lr)` with torch defaults: β = (0.9, 0.999), ε = 1e-8, weight decay 0.01, no scheduler, amsgrad off | `doco.py:63-64`; `run_sm8.py:72` | VERIFIED (defaults) | Put them in the hyperparameter table |
| 9 | γ = 6.5 | Set once as the native/persistent median live step-norm ratio, measured on the Places365 dev smoke without labels; never grid-searched | `run_sm8.py:6-7,57` | VERIFIED | State the derivation (label-free step-size matching) |
| 10 | Persistence vs lr scaling isolated | Not isolated in reported results: existing cells are reset@η (A0), persistent@η (PO), persistent@γη (PO_LR), all Places365 seed 1 only. The reset@γη cell and the fair grid are the running 5080 E3 | `strong_method/RESEARCH_LOG.md`; `PILOT_PACE_ABL.md` A2 | UNVERIFIED | Any claim that persistence (not lr) causes the gain is a hypothesis until E3 |
| 11 | L = original DOCO loss | L = ‖σ_P − σ_S‖₂ + ‖μ_P − μ_S‖₂ + β‖S_P − S_raw‖_F, β = 0.5. Statistics over the routed-ID prompted CLS (torch std, unbiased); S = pairwise cosine matrices; source (σ_S, μ_S) = DOCO `train_info` | `doco.py:409-433` | VERIFIED | — |
| 12 | Routing | Score_i = 100·(1 − max_c cos(f_i^route, w_c)), with w_c = head weight rows and f^route = CLS under the saved prompt (raw CLS before the first adaptation); FIFO of 512 scores; KMeans(k = 2, random_state 0, n_init 10) on the pool; the lower-centre cluster is ID | `doco.py:80-160` | UNSTATED | Cite as adopted from DOCO, one sentence |
| 13 | f_{t,i} = "CLS embedding after prompt adaptation" | Routed-ID logits come from the forward **before** `optimizer.step` of the same batch. Routed-OOD logits come **after** the step, with the just-updated raw prompt. Bootstrap batch: ID logits from the 50th forward | `doco.py:181-190,215-225,241-247,276-300,429-433` | PARTIAL | "Features of the current prompt state; for routed-ID samples the state before the batch's update, for the remaining samples after it (inherited from DOCO)" |
| 14 | P_cal = entire batch | K2 batch moments use all 64 rows (known + unknown, ID- and OOD-routed) | `final_tables_k2.py:44-47` | VERIFIED | — |
| 15 | K2 Eq. (3)-(4) | μ_B = mean, σ_B = numpy population std (ddof 0) + 1e-6; μ̂ ← 0.9μ̂ + 0.1μ_B; σ̂ ← 0.9σ̂ + 0.1(σ_B + ε); init from the first batch (σ̂_1 = σ_B,1 + ε); update **before** calibrating the batch; f̃ = (f − μ̂)/σ̂ ⊙ σ_S + μ_S; no extra ε in the denominator; state carried across domains, new per stream | `final_tables_k2.py:38-50`; `tables_part2.py:82` | VERIFIED | Matches Eq. (3)-(4) exactly; keep "EMA of standard deviation, not variance" |
| 16 | Embeddings extracted vs reconstructed | Reconstructed: f = (L − b)W⁺ with W ∈ ℝ^{1000×768}, b ∈ ℝ^{1000} (full column rank), L = raw head outputs (no temperature/softmax) stored as fp16 | `final_tables_k2.py:27,40`; `diag/head_vitb_augreg2_wb.npz` | REPLAY ONLY | Footnote: features are recovered exactly from stored logits; direct extraction is equivalent |
| 17 | Feature space of f and of (μ_S, σ_S) | Both are post-final-LayerNorm CLS: target via `forward_head` (token pool, fc_norm Identity); source `train_info` via `forward_raw_features` (`vit.norm` applied) on **300** clean ImageNet-train images, **without prompts**, kept if entropy < ln(1000)/2 − 1, timm eval transform; global (not class-conditional); 5080 uses the 3060 tensors (hash-checked) | `vpt.py:53-66,88-100`; `doco.py:311-353`; `port_5080/linux_paths.py:81-115` | VERIFIED | Name the source: "DOCO's 300-image source statistics of the frozen backbone (no prompt)" |
| 18 | L2 normalization | None before or after K2 | `final_tables_k2.py:38-50` | VERIFIED | — |
| 19 | Calibrated logits feed back? | No. K2, LOGP and ZRUN outputs are never read by routing, loss or memory | `tables_part2.py` (offline); `doco.py` (no hook) | VERIFIED | State it explicitly |
| 20 | DINOv2 model | Official `dinov2_vitl14_lc` (ViT-L/14 pretrain + Meta's linear4 ImageNet-1k head), local hub cache, eval, `requires_grad = False` | `prompt_dino.py:29-46` | VERIFIED | — |
| 21 | DINOv2 class score | logits_D = W_D·[c¹; c²; c³; c⁴; mean_j z⁴_j] + b_D. Here c^l is the LayerNorm'd CLS of the last 4 blocks, z⁴ the LayerNorm'd patch tokens of the last block, W_D ∈ ℝ^{1000×5120}. No prototypes or temperature | hub `dinov2/hub/classifiers.py:20-40,62-80`; `dinov2/models/vision_transformer.py:306-320` | VERIFIED | Say "its released linear classifier" |
| 22 | DINOv2 preprocessing | Resize 256 bicubic, CenterCrop 224, ImageNet mean/std (differs from the ViT P1 transform); same images and order as the ViT stream | `shared_trunk/run_st.py:68-71`; `dino_list_infer.py` | VERIFIED | Mention per-encoder native preprocessing |
| 23 | DINOv2 affects adaptation? | No; logits are a separate offline cache, class order = ImageNet-1k index (DINOv2-L alone 62.2% ACC confirms alignment) | as above | VERIFIED | — |
| 24 | Eq. (5) LOGP over C_{t,i}, weight α | ŷ = argmax over **all 1,000 classes** of ½ log softmax(K2 logits_V) + ½ log softmax(logits_D); no top-k, no temperature | `tables_part2.py:101-103`; `final_system.py:35-36` | MISMATCH (candidate set) / VERIFIED (α = ½) | Replace C_{t,i} with 𝒴_S; α = 0.5 fixed |
| 25 | How α was chosen | Fixed-weight grid in DB1 on **dev streams Places365 + SSB-Hard (seed 1, labels)**; 50/50 best, whole grid within 0.3 H | `dual_backbone/PROTOCOL_DB1_DEV.md:48-58`; `RESEARCH_LOG.md` (DB1 analysis A/B) | VERIFIED, with caveat | Say "set to equal weights; a coarse grid on two development streams showed ≤ 0.3 H spread" |
| 26 | Eq. (6) ZRUN | z_t^m = (s^m − m^m_{t−1})/√v^m_{t−1}, with s^m = logsumexp(logits^m) (= −energy; higher = known). m, v = EMA (0.99) of batch **mean** and batch **variance** (ddof 0) of the scores. First batch: m, v from the batch itself, v + 1e-8; **no ε_s** afterwards; update after scoring the batch; state per stream across domains; λ_V = λ_D = 1; V score from K2 logits | `final_system.py:32,43-57`; `tables_part2.py:83,112-119` | MISMATCH (estimator, ε, first batch) | σ̂ = √(EMA variance); drop ε_s (or state 1e-8 at init only); λ = 1; first batch self-normalised |
| 27 | Detection decision | Ranking only (AUROC with known = positive); no threshold | `tables_part2.py:120` | VERIFIED | State "threshold-free; evaluated by AUROC" |
| 28 | P1 target normalization | Part of the reported system (DOCO+P1, F, PACE all use it); **absent from the manuscript**. Comparators will run native (decision 2026-11-27) | `preprocessing_table1/runtime.py:37-61`; `README.md` | MISMATCH (omission) | Add as a component plus an ablation (DOCO native vs DOCO+P1) |

## 2. B. Mismatches and consequences

1. **P1 is missing from the method (28).** The algorithm as written would not reproduce the numbers. The ViT receives
   [0,1] inputs natively, while the backbone and DOCO's source statistics expect Normalize(0.5). Since comparators are now run
   natively, part of PACE − DOCO is the P1 gain. Disclose it and give its own ablation row. Reviewers may also call it an
   input-pipeline correction rather than a method.
2. **ZRUN estimator (26).** The paper describes an SD estimator with ε_s and history-only normalisation. The code uses
   √(EMA of batch variance), no ε_s, and self-normalises the first batch. Results are unaffected, but Eq. (6) must change.
3. **Candidate set (24).** C_{t,i} suggests a subset; the code uses all 1,000 classes.
4. **Adaptation details (5, 6, 7, 13).** These are missing:
   - optimization uses the current routed-ID samples only, with no sample memory;
   - the 50-step bootstrap at η with fresh state;
   - K = 1 refine steps at γη;
   - the skip rule;
   - the saved-prompt EMA;
   - pre- vs post-update logits.

   None of this changes the numbers, but Eq. (2) with a single K and γη is inaccurate for the bootstrap.
5. **Persistence vs lr (10).** The reported results do not separate them. Until 5080 E3 finishes, "retaining optimizer
   state preserves historical gradient statistics" is a mechanism hypothesis, not a demonstrated cause.
6. **The calibration narrative (Sec. B, D).** "Samples excluded from optimization may still provide useful information
   about the target distribution" is supported **for detection**:
   - E4/A1: all-batch moments beat routed-known moments (−0.28 H IN-C, −0.13 LAION; CI < 0).
   - The true-unknown oracle population gives the highest AUROC; the true-known oracle gives the lowest.

   It is **not** supported as better *representations* for classification:
   - K2 changes ACC by +0.05 to +0.15;
   - 0.45% of knowns go wrong→correct and 0.36% correct→wrong.

   K2's gain also depends on the unknown share (A3: −0.19 H at 10% unknown, +0.71 at 90%). The text must say that the
   gain is mainly a detection effect, that it arises because unknowns shift the mixed-batch moments, and that it is a
   limitation when unknowns are rare.

## 3. G. Leakage, oracle use and hyperparameter selection

- **No target labels** enter routing, loss, EMA, optimizer, K2, LOGP or ZRUN (all code above). No future data: K2 uses the
  current and past batches (within-batch transductive, as in BN-style TTA), and ZRUN uses past statistics except
  self-normalising batch 1.
- **Label-informed selection (must be disclosed):**
  - The fusion weights and ZRUN were chosen on dev streams **Places365 and SSB-Hard** with labels (DB1). Both streams are
    part of the 6-stream IN-C average. The 5080 Part 5 "confirmatory" set excludes only Places365, so it still contains
    SSB-Hard (mismatch with DB1's dev definition).
  - The K2 family and ρ came from exploratory diagnostics (d30/d31) that looked at all six IN-C streams.

  So IN-C is a development benchmark. LAION-C and the closed-set IN-A/R/Sketch/L were evaluated after PACE was frozen; they
  are the out-of-sample evidence. γ was set label-free.
- **Oracle-only analyses** (labelled as such, never in the method): E4 P6/P7, CK2 O-class/O-group, AGR grid, A1 K-orc.
- **Test-set exploration not used for selection:** 5080 E9 α_cls on LAION (0.75 better) was explicitly not adopted.

## 4. C. Canonical equations (consistent notation)

Batch B_t = {x_{t,i}}, i = 1..N (N = 64); prompt tokens P ∈ ℝ^{8×768}; frozen ViT trunk φ and head (W ∈ ℝ^{1000×768},
b ∈ ℝ^{1000}); target transform T_P1(x) = (x_[0,1] − 0.5)/0.5.

1. **Routing (DOCO).** r_{t,i} = 100(1 − max_c cos(φ(T x_{t,i}; P̄_{t−1}), w_c)); Q ← FIFO_512(Q ∪ {r_{t,i}});
   B̂_t^ID = {i : KMeans₂(Q) assigns r_{t,i} to the lower centre}.
2. **Adaptation (F).** If |B̂_t^ID| > 1:
   - bootstrap (first time): P ← P_init, ω ← ∅, 50 AdamW steps at η;
   - else: P ← P̄_{t−1}, ω ← ω_{t−1}, one AdamW step at γη.

   Loss: L_t = ‖σ(F_t^ID) − σ_S‖₂ + ‖μ(F_t^ID) − μ_S‖₂ + β‖S(F_t^ID) − S(F_t^{ID,raw})‖_F.
   Saved prompt: P̄_t = (1 − α)P̄_{t−1} + αP, with α = 0.999.
3. **Features and logits.** z_{t,i} = W f_{t,i} + b; f_{t,i} is the post-LN CLS under P̄_{t−1} for i ∈ B̂^ID and under the
   updated P for the other samples.
4. **K2.** μ̂_t = ρμ̂_{t−1} + (1 − ρ)μ_B,t; σ̂_t = ρσ̂_{t−1} + (1 − ρ)(σ_B,t + ε), with (μ̂_1, σ̂_1) = (μ_B,1, σ_B,1 + ε);
   f̃_{t,i} = σ_S ⊙ (f_{t,i} − μ̂_t) ⊘ σ̂_t + μ_S; z̃_{t,i} = W f̃_{t,i} + b.
5. **Classification.** ŷ_{t,i} = argmax_{c ∈ 𝒴_S} ½ log softmax(z̃_{t,i})_c + ½ log softmax(z^D_{t,i})_c.
6. **Detection.** s^V = LSE(z̃), s^D = LSE(z^D);
   u_{t,i} = Σ_{m∈{V,D}} (s^m_{t,i} − m^m_{t−1}) / √v^m_{t−1};
   m^m_t = 0.99 m^m_{t−1} + 0.01 mean_i s^m_{t,i}; v^m_t = 0.99 v^m_{t−1} + 0.01 var_i s^m_{t,i};
   (m^m_0, v^m_0) = (mean, var + 10⁻⁸) of batch 1. A higher u means "known".

## 5. D. Chronological pseudocode (one batch)

```
input: batch x (64 images); state: P_init, Pbar, omega, Q (FIFO of 512 scores), mu_hat, sd_hat, (m_V, v_V), (m_D, v_D)
1  xv = Normalize(0.5,0.5)(CenterCrop224(ToTensor(x)))            # P1
2  r  = 100*(1 - max_c cos(CLS(xv; Pbar or none), w_c));  Q.extend(r)
3  id = KMeans2(Q).predict(r) == low-centre cluster
4  if |id| > 1:
5      if Pbar is None:  P = P_init; opt = AdamW(P, lr=eta, fresh); repeat 50: z_id = fwd(xv[id]; P); L.backward(); opt.step()
6      else:             P = Pbar;   opt = AdamW(P, lr=gamma*eta, state=omega); z_id = fwd(xv[id]; P); L.backward(); opt.step()
7      omega = opt.state;  Pbar = 0.001*Pbar + 0.999*P   (Pbar = P after bootstrap)
8  else: z_id = fwd(xv[id]; Pbar)
9  z_ood = fwd(xv[~id]; P)                                            # after the update
10 z = merge(z_id, z_ood)
---- everything below reads only z and DINO logits; nothing flows back ----
11 f = (z - b) @ pinv(W).T           # replay; = post-LN CLS
12 update mu_hat, sd_hat with batch mean / std+eps;  f~ = sd_S*(f-mu_hat)/sd_hat + mu_S;  z~ = f~ @ W.T + b
13 zD = DINOv2_lc(Resize256-bicubic, CenterCrop224, ImageNet-norm(x))   # frozen, cached
14 yhat = argmax(0.5*logsoftmax(z~) + 0.5*logsoftmax(zD))
15 sV = LSE(z~); sD = LSE(zD); u = (sV-m_V)/sqrt(v_V) + (sD-m_D)/sqrt(v_D)   # batch 1: own stats
16 update (m_V, v_V), (m_D, v_D) with EMA 0.99 of batch mean / variance
output: yhat (known class), u (higher = known)
```

## 6. E. Hyperparameters

| Group | Parameter | Value | Source |
|---|---|---|---|
| Stream | batch / domains / per-domain samples | 64 / 15 IN-C sev 5 (6 LAION-C int. 3) / 9,984 | native |
| Input | ViT transform | CenterCrop 224, ToTensor, Normalize(0.5, 0.5) (P1) | ours |
| Prompt | tokens × dim, init | 8 × 768, Xavier-uniform | DOCO |
| Routing | score, FIFO, clustering | 100(1 − max cos), 512, KMeans k = 2 (n_init 10, rs 0) | DOCO |
| Loss | β | 0.5 | DOCO |
| Source stats | images, filter | 300 ImageNet-train, entropy < ln1000/2 − 1, no prompt | DOCO |
| Optimizer | AdamW β1, β2, ε, wd | 0.9, 0.999, 1e-8, 0.01 (torch defaults) | DOCO |
| Optimizer | η, bootstrap steps, refine steps | 0.1, 50, 1 | DOCO |
| F | γ, state | 6.5 (label-free step-size match), carried across batches/domains, reset per stream | ours |
| Saved prompt | α | 0.999 (weight of the new prompt) | DOCO |
| K2 | ρ, ε, std | 0.9, 1e-6 added to batch SD, population | ours (moment matching is standard) |
| LOGP | weights | ½, ½, all 1,000 classes | ours (dev grid) |
| ZRUN | momentum, init ε, λ | 0.99, 1e-8 (init only), 1, 1 | ours (dev) |
| DINOv2 | model, transform | ViT-L/14 + linear4 head, Resize 256 bicubic / CenterCrop 224 / ImageNet norm | Meta |

## 7. F. Adopted vs modified vs candidate contributions

- **Adopted:**
  - DOCO routing, loss, prompt, bootstrap/refine schedule, saved-prompt EMA and source statistics;
  - AdamW;
  - energy (LSE) score;
  - z-scoring of scores;
  - log-probability averaging;
  - DINOv2-L/14 with its released linear head;
  - per-dimension moment re-standardisation (the same operation family as BN-statistics adaptation / feature alignment).
- **Our implementation changes:**
  - P1 input normalisation;
  - carrying AdamW state across DOCO's per-batch optimizer re-creation, with label-free step-size matching (γ);
  - applying moment re-standardisation post hoc to the adapted CLS with a continual EMA over the whole mixed batch and
    DOCO's source moments;
  - the two-encoder late fusion (LOGP + ZRUN).
- **Candidate contributions (to be argued with evidence, not by combination):**
  1. The diagnosis that DOCO's per-batch optimizer re-creation discards adaptation state. Whether persistence rather than
     a larger lr helps is pending 5080 E3.
  2. The empirical finding that whole-batch (mixed known/unknown) moment calibration improves open-set detection and why:
     unknowns shift the moments. This includes its dependence on the unknown ratio as a stated limitation.
  3. A frozen complementary encoder whose fusion beats the encoder-matched baseline (PACE − DOCO+DINOv2 > 0, H1c/H1d).

  Novelty must not rest on "combining" these operations.

## 8. H. Corrected Methodology (concise, conference English)

**A. Problem formulation.** We consider open-set continual test-time adaptation: an unlabeled stream of batches
B_t = {x_{t,i}} arrives sequentially under evolving corruptions, and each sample belongs either to a known class in 𝒴_S or
to an unknown class. Without target labels, the model must classify known samples and rank unknown samples below known
ones. Following DOCO [REF], a frozen source ViT-B/16 and its classifier are adapted only through L = 8 input prompt tokens.

**B. Overview.** PACE keeps DOCO's selective prompt adaptation, which updates the prompt on samples routed as known, and
adds three changes. First, the target images use the same input normalisation as the source model (Normalize(0.5, 0.5)),
which the native pipeline omits. Second, the prompt optimizer keeps its state across the stream. Third, a training-free
calibration of the adapted features is estimated on the whole batch, and its output is fused with a frozen DINOv2
encoder. Calibration and fusion act only on the outputs; they never influence routing or prompt updates.

**C. Persistent prompt adaptation.** We adopt DOCO's routing, objective and update schedule unchanged. The routing scores
are prototype cosine distances, clustered with a 512-score FIFO and k-means. The objective is a source-moment alignment
plus a β-weighted structure term. The schedule is a 50-step bootstrap on the first batch with more than one routed
sample, then one step per batch. DOCO re-creates its AdamW optimizer at every batch, which discards the first- and
second-moment estimates and the step counter. PACE instead carries this state across batches and domains within a stream
and resets it only at the stream start. Because the carried second moment shrinks the effective step, the refine learning
rate is scaled by γ = 6.5, set without labels to match the median step size of the native optimizer. The 50-step
bootstrap keeps the native learning rate.

**D. Online feature calibration.** Let f_{t,i} be the post-LayerNorm CLS feature that produced the prediction of x_{t,i}.
For every batch we compute the per-dimension mean μ_B and population standard deviation σ_B over **all** samples,
including those not routed to adaptation. We track them with exponential moving averages, μ̂_t = ρμ̂_{t−1} + (1−ρ)μ_B,t
and σ̂_t = ρσ̂_{t−1} + (1−ρ)(σ_B,t + ε), initialised at the first batch, kept across domains, and updated before the batch
is calibrated. Each feature is mapped as f̃ = σ_S ⊙ (f − μ̂_t)/σ̂_t + μ_S onto DOCO's source moments (300 clean source
images, no prompt). The calibrated logits W f̃ + b are used for prediction only. In our experiments f is recovered exactly
from the stored logits through the pseudo-inverse of the frozen head. Empirically the gain of this step is mainly in
detection: the unknown samples in the batch shift its moments. The effect therefore weakens when unknowns are rare
(Sec. X).

**E. Complementary encoder and fusion.** A frozen DINOv2-L/14 with its released linear ImageNet classifier processes the
same images with its own preprocessing. Classes are predicted over all 1,000 ImageNet classes by averaging the
log-probabilities of the calibrated ViT and of DINOv2 with equal weights. For detection, each encoder's negative energy
s^m = log Σ_c exp z^m_c is standardised by the running mean and variance of its past batches (EMA 0.99; the first batch
uses its own statistics), and the two standardised scores are summed. Larger values indicate known samples. Detection is
evaluated threshold-free by AUROC. The fusion weights were fixed to equal values after a coarse check on two development
streams.

## 9. Verdict

**MAJOR METHODOLOGY MISMATCH, fixable by text corrections without new experiments.** Reasons:
- the omitted P1 component, which the reported numbers depend on;
- the incorrect detection estimator (Eq. 6) and candidate set (Eq. 5);
- the under-specified adaptation (bootstrap vs refine, γ on refine only);
- the calibration narrative, which must be reframed as a mainly detection-side, composition-dependent effect.

With the corrections in §2 and the Methodology in §8, the description matches the code (status would become READY AFTER
MINOR CORRECTIONS). The persistence-vs-lr claim stays a hypothesis until 5080 E3 reports.
