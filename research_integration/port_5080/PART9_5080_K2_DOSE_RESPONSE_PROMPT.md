# PART 9 (RTX 5080): K2 calibration-population dose-response (oracle) + label-free unknown-enriched calibration

CPU only. No GPU, no new ViT or DINOv2 inference. Replay of K2 on stored logits, exactly like E4
(`04_population/population_ablation.csv`). Independent of PART 7 / PART 8 except where section 4 names their lists; run
the r 0.50 part immediately, the other ratios once their logits exist.

## 1. Objective
E4 shows that H rises with the true-unknown share of the samples that enter the K2 moments (P6 0% < P2 < P4/P5 ~ P1 <
P3 < P7 100%, on IN-C and LAION-C). Only P1, P4/P5, P6 and P7 are free of routing selection, so the claim
"more unknowns in the calibration statistics -> better detection" rests on three clean points. PART 9 asks:

- **Q1 (dose-response, oracle, diagnostic):** with the sample count held fixed, is ΔH a monotone increasing function of
  the true-unknown share q of the K2 calibration sample? What is the slope, and through which quantity does it act
  (σ̂, μ̂, known/unknown energy)?
- **Q2 (label-free, candidate method component):** can a label-free selection of the most unknown-looking samples of the
  batch recover part of the P7 - P1 headroom (+0.96 H IN-C, +0.60 LAION-C) without collapsing at low unknown ratio?

Labels are used in Q1 to build the calibration sample on purpose (oracle; never a method). In Q2 labels are used only
for evaluation and for reporting the purity of the selected set.

## 2. Base system (as E4, verify, do not assume)
- Config **FK** = F+K2 without DINOv2, exactly the E4 configuration (E4 P1 IN-C avg H 74.20, LAION-C 33.36). Import K2,
  RunningZ, the feature reconstruction f = W⁺(z − b) and the E4 population sampler from the module that produced
  `population_ablation.csv`. No copy-paste reimplementation.
- Config **PACE** (A111, + DINOv2-L, fusion as `frozen_config.yaml`) is reported as a secondary, descriptive row for Q1
  and Q2 at r 0.50 only.
- K2 transform is always applied to the WHOLE batch. Only the sample that supplies the batch moments (μ̂, σ̂, then EMA
  ρ 0.9) changes between arms. Continual K2 state across the 15 domains as in E4.

## 3. Arms
### Q1 dose-response (oracle)
Per batch: N_cal = 32 (the E4 P6/P7 size). q ∈ {0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1}:
round(32 q) true unknowns + the rest true knowns, drawn without replacement inside the batch, uniformly within each label
group. 5 draws (sampler seeds 0-4); report the mean over draws. If a batch has fewer than the required count in a group,
fall back exactly as E4 does and count `fallback_batches` per arm.
Arms D000 ... D100 (q x 100). D000 and D100 are P6 and P7 by construction.

### Q2 label-free unknown-enriched calibration
Per batch, unknown score u_i = −lse(K2_prev(V_i)), where K2_prev is the K2 state BEFORE this batch's update (causal: the
selection never sees the moments it will produce). For batch 0 of the stream use the source-initialised K2 state as E4.
Arms:
- **X25 / X50 / X75:** moments from the top κ = 25 / 50 / 75% of the batch by u (most unknown-looking).
- **X50-rand:** a random 50% of the batch (size control for X50).
Report for each the true-unknown share of the selected set (purity, evaluation only) next to H.

## 4. Data
- r 0.50: IN-C and LAION-C, 6 OOD x 15 domains x seeds 1-3 (the E4 data). Primary for Q1 and Q2.
- r 0.10 / 0.25 (E5A lists, `work_r010`, `work_r025`) and r 0.75 / 0.90 (PART 7 outputs): IN-C, seed 1, FK only, Q2
  arms + P1 + P0. Purpose: the low-ratio risk of Q2. Non-native construction at r > 0.5 (A7) is stated in every row.
- Validate every list sha256 against the existing manifests; never regenerate a list.

## 5. Gates before any number is read
- **G0 parity:** the new evaluator reproduces E4 P0, P1, P6, P7 IN-C and LAION-C avg H bitwise (P1 74.20 / 33.36,
  P6 72.34 / 32.29, P7 75.16 / 33.96 to the stored precision) when q = 0 / 1 uses the E4 sampler and seed. If D000 / D100
  use a different draw than P6 / P7, reproduce P6 / P7 first with the E4 seed, then add the 5-draw arms. Mismatch -> stop.
- **G1 causality (Q2):** a unit test proves u for batch t is computed from K2 state t−1 only (perturb batch t's moments,
  u_t unchanged).
- **G2 whole-batch transform:** in every arm the transformed batch has the same number of rows as the input batch.
- Commit `experiment_config.yaml` with amendment **A9** ("PART 9, researcher decision 2026-12-02, before any number;
  Q1 oracle diagnostic, Q2 label-free candidate; decision rule section 7 fixed now") before the first replay.

## 6. Metrics and logs
- Per arm, domain, stream, seed: ACC, AUROC, H; ΔH and ΔAUROC vs P1 (same stream, seed, domain).
- **Mechanism log, Q1 only:** per arm and domain, (a) median over the 768 dims of σ̂ / σ_S, (b) ||μ̂ − μ_S|| / ||σ_S||,
  (c) mean lse after K2 for knowns and for unknowns separately, (d) d' of the score. Report these against q.
- **Q1 statistics:**
  - Slope of ΔH on q: per (stream, seed) ordinary least squares over the 9 q values (draw mean). Point = mean slope.
    95% CI = cluster bootstrap over the 6 streams, B 10000.
  - Monotonicity: per (stream, seed), Spearman ρ(q, ΔH) and the count of adjacent increases (out of 8). Report the
    median ρ and the share of (stream, seed) units with ρ > 0.
- **Q2 statistics:** ΔH vs P1 with the same cluster bootstrap over streams (CI95), wins over the 90 (stream, domain)
  units (seed mean), Wilcoxon p, Holm over the three X arms within each benchmark.

## 7. Decision (fixed now, Q2 only; Q1 is descriptive evidence for the paper's claim A)
1. Select κ* on **IN-C r 0.50**: the X arm with the largest mean ΔH vs P1.
2. **GO** to a frozen method candidate "K2-X" iff ALL of:
   - (a) IN-C r 0.50: X(κ*) − P1 ≥ +0.30 H, CI95 lower bound > 0, ≥ 60/90 wins;
   - (b) X(κ*) − X50-rand > 0 with CI95 lower bound > 0 (the gain is selection, not sample size);
   - (c) IN-C r 0.10 and r 0.25 (seed 1): X(κ*) − P1 ≥ −0.10 H (no collapse at low unknown ratio);
   - (d) LAION-C r 0.50 with the SAME κ* (no re-selection): X(κ*) − P1 > 0 with CI95 lower bound > 0.
   State in the report that LAION-C is not pristine for population questions (E4 was read on it).
3. Otherwise **NO-GO**: report the numbers; K2 stays whole-batch. Do not move a threshold after seeing a number.

Q1 is reported whatever the outcome. Claim A ("more true unknowns in the K2 statistics -> higher H") is supported iff the
mean slope is > 0 with CI95 lower bound > 0 on both benchmarks and ρ > 0 in ≥ 80% of (stream, seed) units.

## 7b. Expected cost
CPU replay only; E4 took minutes per arm. 9 q x 5 draws x 2 benchmarks x 18 (stream, seed) plus Q2: run in parallel
workers on the CPU, leave at least 4 cores free. If a GPU job of ours or of others is running, this CPU job may still run.

## 8. Outputs (new directory, E4 untouched)
- Code: `research_integration/port_5080/pace_final/k2_dose_response.py` (imports the E4 modules).
- Committed results in `research_integration/port_5080/PACE_FINAL/04_population/dose_response/`:
  - `experiment_config.yaml` (A9)
  - `parity_G0.md`
  - `dose_response_per_domain.csv`
  - `dose_response_summary.csv` (arm, benchmark, q, ACC, AUROC, H, ΔH, CI)
  - `dose_response_slope.csv`
  - `mechanism_by_q.csv`
  - `unknown_enriched_summary.csv` (Q2 arms, purity, ΔH, CI, wins, p, Holm)
  - `unknown_enriched_ratio.csv` (r 0.10-0.90)
  - `validation_report.md`
  - `reproducibility_manifest.md` (commit hash, list sha256, commands, logs)
- Figures (PDF + PNG 300 dpi, serif font, Okabe-Ito colours, 7.16 in wide, hatched or hollow markers for oracle arms):
  - `fig_dose_response.pdf`: (a) ΔH vs q, IN-C and LAION-C, mean over streams with CI band, per-stream thin lines;
    (b) ΔAUROC vs q; (c) σ̂/σ_S and known/unknown lse vs q.
  - `fig_unknown_enriched.pdf`: ΔH vs P1 for X25/X50/X75/X50-rand at r 0.50 (both benchmarks), and ΔH vs r for X(κ*).
- Append "E4b dose-response + unknown-enriched calibration (A9)" to TIER2_REPORT.md with the decision line.

## 9. Final analysis (answer from the numbers; no predetermined conclusion)
1. Is ΔH(q) monotone with a positive slope on both benchmarks? Where is it steepest?
2. Which mechanism quantity tracks q: σ̂, μ̂, or the known/unknown energy gap?
3. Does X(κ*) beat P1 and X50-rand, and how much of the P7 − P1 headroom does it recover (ratio of gains)?
4. How does purity of the selected set relate to the gain (one point per arm and ratio)?
5. Does X(κ*) hold at r 0.10 / 0.25?

## 10. Fixed rules
- 5080 numbers only; never substitute 3060 values. Labels only as stated in section 1.
- No GPU use. No downloads. No deletion; failed runs go to `failures/`. /mnt/data_recovery is read-only.
- Commit to setup-5080. Text files must be LF (`grep -c $'\r'`). End commit messages with
  `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`
- Continue automatically after each stage report. Stop only on HARD FAIL, BLOCKED or a decision outside this prompt.
