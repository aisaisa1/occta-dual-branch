# PACE design ablations: population separation (A1), optimizer persistence vs lr (A2), unknown composition (A3)

Frozen 2026-11-25, committed before any number of this study was computed. PACE itself stays frozen (conference paper):
these are analyses OF PACE. A result in favour of a variant is not swapped into PACE; it goes to TRIADE or a later spec.
Machine: RTX 3060 stored runs (IN-C sev 5, 15 domains, 6 OOD streams, seeds 1-3 = tags main/seed2/seed3, unknown ratio
0.50). No LAION (stays untouched). These numbers are 3060 numbers and are never put in one table with 5080 numbers.
Labels: offline evaluation only, except the arm marked ORACLE (label-informed ceiling, descriptive only).
Code: `research_integration/strong_method/diag/pilot_pace_abl.py` (A1, A3: CPU only). A2 needs GPU and starts only after
explicit authorisation (section A2).

Common definitions
- F = PO_LR logits (E:/DOCO_SM/runs/<tag>/<stream>/PO_LR/<domain>/outputs.npz), routing mask `used` = samples DOCO's native
  routing admitted to the update in that batch (decided before the update, so causal). DINOv2-L lc logits from
  E:/DOCO_DB_3060/dinov2_l14_lc/imagenet_c.
- K2 = final_tables_k2.K2 formula (f = (L-b)W^+, EMA 0.9 per-dimension batch mean/std, re-coloured with source moments
  source_stats_3060.pt, mapped back), state carried across the 15 domains of a stream, batch 64 in stored order.
- PACE config: class = (logsm K2(F) + logsm DINO)/2, score = Z(lse K2(F)) + Z(lse DINO), RunningZ as tables_part2.
  FK config: same without DINOv2 (class logsm K2(F), score lse K2(F)). Metrics ACC, AUROC, H per domain.
- Unit = (stream, domain), seed mean: 90 units. Paired contrasts: mean d, wins (d > 0), Wilcoxon p.

## A1. Is population separation needed for the K2 moments?
Only the population from which K2 estimates its batch moments changes; the calibration is applied to every sample.
- K-all: all 64 samples (= PACE).
- K-rk: routed-known (`used` = 1).
- K-ru: routed-unknown (`used` = 0), negative control.
- K-rand: uniformly random subset of the batch of the same size as K-rk in that batch; 5 draws (rng seeds 0-4), H
  averaged over draws per unit (size control: separates "which samples" from "how many").
- K-orc: true knowns (ORACLE, ceiling, descriptive).
- none: F without K2 (reference).
Rule for a subset with < 2 samples in a batch: the EMA is not updated in that batch (previous moments are used; before the
first update the features pass through uncalibrated).
Also reported per arm (descriptive): moment error vs the true-known moments of the same batch,
e_mu = mean_j |mu_ema,j - mu_kn,j| / sd_src,j and e_sd = mean_j |log(sd_ema,j / sd_kn,j)|, averaged over batches.

Decision (PACE config, 90 units):
- SUPPORTED ("separation needed") iff H(K-rk) - H(K-all) >= +0.50 with >= 60/90 wins AND H(K-rk) - H(K-rand) >= +0.50
  with >= 60/90 wins.
- REFUTED ("global K2 suffices") iff mean H(K-rk) - H(K-all) <= 0 and wins <= 45/90.
- Otherwise INCONCLUSIVE.

## A3. Sensitivity of the calibration to the unknown composition (CPU, F trajectory fixed)
Unknown fraction r in {0.10, 0.25, 0.50, 0.75, 0.90}. Per domain the stored stream (4992 known + 4992 unknown) is
subsampled without reordering: r < 0.5 keeps all knowns and n_u = round(4992 r / (1 - r)) unknowns; r > 0.5 keeps all
unknowns and n_k = round(4992 (1 - r) / r) knowns; r = 0.5 is the stored stream. Subsample rng seed 0, the same index set
for every arm; then re-batched into 64 (last partial batch processed as is). The adapted logits of F come from the r = 0.50
trajectory: A3 measures the sensitivity of K2 and of the fusion only, not of the prompt adaptation (stated in the report).
Arms: none, K-all, K-rk (A1 definition; the `used` flag travels with its sample).
Reported per r (descriptive): ACC, AUROC, H; e_mu, e_sd (vs true-known moments of the batch); known classification margin
(top-1 minus top-2 of the class log-probability, mean over knowns); detection separation
d' = (mean score known - mean score unknown) / pooled sd.
Decision (PACE config): K2 is "composition-robust" iff, at every r, H(K-all) - H(none) has mean >= 0 with >= 45/90 wins.
Otherwise report the r values where it fails ("composition-sensitive"). Everything else is descriptive.

## A2. Optimizer persistence vs learning rate (GPU, factorial, NOT authorised yet)
Factor O in {reset (native: AdamW re-created per batch), persistent (state carried, as F)} x refine lr scale
s in {1, 2.5, 6.5, 13}; bootstrap always native lr. Existing on 3060: reset s=1 (A0 / P1 cache), persistent s=1 (PO),
persistent s=6.5 (PO_LR). New arms via a NEW wrapper (run_sm8.py untouched): reset s in {2.5, 6.5, 13}, persistent
s in {2.5, 13}.
- Stage D (dev, fair lr): places365, seed 1, 15 domains, all 8 cells. s*_O = argmax over s of mean H of F alone (no K2, no
  DINO) for each O separately, the same grid and budget for both. Also reported: the 2x4 table and the interaction.
- Stage T (test): streams textures, inaturalist, sun, ssb_hard, ninco, seeds 1-3, cells (reset, s*_reset) and
  (persistent, s*_persistent); existing runs reused when s* hits an existing cell.
- Decision (75 units = 5 streams x 15 domains, seed mean): persistence helps beyond lr iff H(persistent, s*_p) -
  H(reset, s*_r) >= +0.50 with >= 50/75 wins, for F alone; also reported for PACE config.
- Cost (3060, ~66 min per arm per stream): Stage D 5 new arms ~5.5 h; Stage T up to 2 cells x 5 streams x 3 seeds
  ~16 h worst case, less when existing cells are reused. One GPU job at a time.

### Amendment A2-1 (2026-11-25, before any A2 run): machine = RTX 5080
A2 runs on the 5080 (so it can enter the PACE paper ablation, all 5080), instruction:
`research_integration/port_5080/PART4_5080_PROMPT.md`. Grid, selection rule, test streams, seeds and decision are
unchanged. On the 5080 the persistent s=1 cell (PO) does not exist, so Stage D runs 6 new arms (RS25, RS65, RS130, PS10,
PS25, PS130); RS10 = P1 cache, PS65 = PO_LR. Added parity gates: RS10 and PS65 re-run through the new harness must be
bitwise identical to the P1 cache and to the existing PO_LR on domain 0. A1/A3 stay on the 3060 (CPU, stored logits).

### Amendment A2-2 (2026-11-25, before any A2 run): grid = PACE_FINAL_SPEC E3
User decision 2026-11-25, following `port_5080/PART5_5080_PROMPT.md` conflict C5 (E3 supersedes the Part 4 grid). No A2 run
had been started (the Part 4 chain only waited for the GPU), so the grid is replaced before any number exists:
- Refine lr scale grid, both O (reset and persistent): s in {1, 2, 4, 6.5, 8, 10} (was {1, 2.5, 6.5, 13}).
  Arms: RS10 RS20 RS40 RS65 RS80 RS100 and PS10 PS20 PS40 PS65 PS80 PS100. RS10 = P1 cache and PS65 = PO_LR are reused,
  so Stage D runs 10 new arms. RS25 / RS130 / PS25 / PS130 are not run.
- Unchanged: selection rule (s*_O = argmax mean H of F alone on Places365 seed 1, ties -> smaller s), test streams,
  seeds, decision rule (+0.50 H and >= 50/75 wins, F alone), Gates 1-5 of PART4_5080_PROMPT.md.
  E3 mapping: O0 = RS10, O1 = PS10, O2 = RS65, O3 = PS65, O4 = reset@s*_r, O5 = persistent@s*_p.
- Added E3 per-step logging in `run_lrf.py` (grad norm, delta-prompt norm, exp_avg / exp_avg_sq norms, cos grad t vs t-1,
  AdamW step, state reset, loss, NaN/Inf, accepted/rejected) as output only (read-only optimizer hooks); Gates 1-2
  (RS10 == P1 cache, PS65 == PO_LR, bitwise) are run with the logging on.
- GPU (user decision 2026-11-25): accuracy runs may share the GPU with other users' jobs while the total stays < 14 GiB,
  without touching those jobs; this is logged and the timing of these runs is not used for any cost table (E8 timing
  waits for an idle GPU).
