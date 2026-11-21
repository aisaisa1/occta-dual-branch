# Feasibility audit: an update-level evaluation metric for OCTTA (2026-11-21; CPU / read-only)

Written and committed BEFORE the retrospective validation was run. Labels are used only for offline evaluation.

## 1. Literature-gap matrix (web-checked 2026-11-21; snippets only where marked)
| Metric / work | Unit | Separates known acceptance from unknown rejection | Paired on identical samples | Per update (before vs after) | Help vs harm split | Open-set |
|---|---|---|---|---|---|---|
| DOCO ACC / AUROC / H (CVPR 2026) | stream | ACC vs AUROC, no joint operating point | across methods only | no | no | yes |
| FPR95 | stream | unknowns at 95% known TPR | no | no | no | yes |
| OSCR (Dhamija et al. 2018) | stream | **yes** (CCR vs FPR curve) | no | no | no | yes |
| AURC / risk-coverage (Geifman et al.; AUGRC critique arXiv 2407.01032) | stream | selective risk, not open set | no | no | no | no |
| Forgetting / backward transfer (continual learning; CTTA re-evaluation of source) | task | no | yes (re-evaluation) | per task | no | no |
| Prequential / online evaluation (test-then-adapt; Alfarra et al. ICML 2024) | sample | no | no | implicit | no | no |
| Tempora (Sreeram et al., ICML 2026, arXiv 2602.06136) | stream under latency | no | no | no | no | closed set |
| "When Should We Intervene at Test Time?" (arXiv 2610.37658; snippet) | batch | no | **yes, retain vs undo on identical inputs, next-batch effect** | **yes** | harmful-batch rate | closed set (not verified) |
| Positive-part regret + harmful-batch fraction vs frozen backbone (arXiv 2609.34638, time series; snippet) | batch | no | yes | vs frozen | yes | no |
| Own prior work: U1 oracle update diagnostic (update_utility_u1) | stream | no | yes (arms) | no | no | yes |

Gap (narrowed by 2610.37658): a **per-update, paired, two-channel open-set** utility, i.e. the effect of one update on correct
acceptance of knowns and on rejection of unknowns of the *same* next batch. Paired per-update utility itself is not new
(closed set). Novelty is not claimed before 2610.37658 and 2609.34638 are read in full.

## 2. Candidates
- **Open-Set Adaptation Utility** (stream-level gain over a frozen reference): informative but equals a paired version of
  existing metrics; low novelty.
- **Routing Opportunity Loss** (native vs oracle admission): needs oracle counterfactual runs per method (our U1: +0.63 ACC);
  costly, method-specific, not a general metric.
- **Continual Update Reliability**: chosen and specified below as OS-UR.

## 3. Flagship: OS-UR (Open-Set Update Reliability)
Stream of batches B_1..B_T; adaptive state theta_t after the update on B_t. Probe for update t = the next batch B_{t+1}
(identical for both states, not yet used by any update, so no in-sample fit). Score s_theta, threshold tau fixed before
the stream (source calibration, 95% known TPR on clean labelled source data) or label-free coverage matching.
  K(theta, B) = |{i in B_K : yhat_theta(x_i) = y_i and s_theta(x_i) >= tau}| / |B_K|      (correct acceptance of knowns)
  U(theta, B) = |{i in B_U : s_theta(x_i) < tau}| / |B_U|                                  (rejection of unknowns)
  dK_t = K(theta_t, B_{t+1}) - K(theta_{t-1}, B_{t+1}),   dU_t = U(theta_t, B_{t+1}) - U(theta_{t-1}, B_{t+1})
Summaries over updates: Net_K = mean dK_t, Net_U = mean dU_t; help / harm rates P(dK_t > 0), P(dK_t < 0) (same for U);
harm tail CVaR_10 = mean of the worst 10% of (dK_t + dU_t) / 2; channel conflict rate P(dK_t * dU_t < 0).
Range: dK, dU in [-1, 1]; rates in [0, 1]. Interpretation: Net_K > 0 and Net_U < 0 = updates buy known accuracy by
absorbing unknowns. Expected properties: zero for a frozen model; invariant to OOD prevalence for the rates (channel-wise
normalisation); paired, so sampling noise comes only from flipped samples. Threshold sensitivity: report tau-sweep (OSCR
style, threshold-free variant: per-window paired change of AUOSCR) and coverage-matched tau at c in {0.4, 0.5, 0.6}.
Relation: averaging K(theta_t, B_{t+1}) over t is the prequential CCR at tau; OS-UR is its per-update first difference,
which the prequential level does not reveal.
Example: B_{t+1} has 32 knowns / 32 unknowns. Before: 22 correct-accepted, 25 rejected. After: 24 correct-accepted (3
gained, 1 lost), 23 rejected (2 lost). dK = +2/32 = +0.063, dU = -2/32 = -0.063: an H-type aggregate barely moves, OS-UR
shows a conflicting update.

## 4. Feasibility from existing logs
- Per-update OS-UR: **not computable retrospectively.** Saved outputs hold one forward per sample (state at its own batch);
  theta_{t-1} applied to B_{t+1} is never evaluated, and no per-batch state is stored. Also, DOCO's native output mixes
  timing: ID-routed samples use pre-update prompts, OOD-routed samples post-update prompts (U1_REPORT.md), so even the
  prequential level is mixed-timing.
- Replay needed: a harness copy (no upstream change) that keeps theta_{t-1} (prompts + prompt statistics + routing memory;
  optimizer state is NOT needed because the snapshot is only evaluated, never trained further) and runs one extra no-grad
  forward of B_{t+1} under theta_{t-1}. Parity check: the adaptive trajectory must stay bitwise identical. Cost: about one
  extra inference forward per batch, roughly +30-40% runtime (5080: about 45 min per arm-stream instead of 30-35).
- Computable now (CPU): a method-level paired variant on identical samples vs a reference arm (DOCO), per window of batches.

## 5. Retrospective validation (CPU, 3060, read-only): `paired_reliability.py`
Arms: Places365 seed 1 (A0 = DOCO reference from the P1 cache; A0X, A0_ALL, ML, PO, PO_LR, PO_LR_ALL, PO_LR_DP10, PO_LR_DP20,
PS_LR, SS, SS10) and Places365 seeds 2-3 (A0, PO_LR, PS_LR). Score = energy of each arm's own logits. tau = label-free
coverage matching per domain (each arm accepts the same fraction c of the domain; c = 0.5 primary, 0.4 / 0.6 sensitivity).
Window = 10 batches. Per arm vs A0: Net_K, Net_U, harm rates, CVaR_10, conflict rate; ranking by H (energy) vs by CVaR_10.
**GO (decided now):** both (1) at least one arm pair with |dH| >= 0.5 whose order reverses under CVaR_10, with the reversal
holding in all 3 seeds for the 3-seed arms or a window-bootstrap 95% CI excluding 0 for seed-1 arms; and (2) at least one
arm with Net_K and Net_U of opposite sign, each CI excluding 0. **NO-GO:** rankings agree (Kendall tau >= 0.9 between the H
and CVaR_10 orders) and no channel conflict. GO only justifies building the per-update replay (GPU, needs approval).

## 6. Q1 assessment (before results)
Metric papers are publishable at top venues only with a broad method sweep showing changed conclusions (Tempora: 11
methods). Here: closest prior work exists (2610.37658), our method coverage is DOCO-family arms, and per-update OS-UR needs
replays for several methods (repo configs exist for TENT, EATA, SAR, OSTTA, UniEnt, STAMP, ViDA, CoTTA). Realistic: a
thesis analysis chapter or workshop paper; a Q1 metric paper only if the per-update version changes rankings across at
least about 6 methods and 2 benchmarks.

## 7. Result (2026-11-21, run after sections 1-6 were committed in ae6da66; PAIRED_RELIABILITY_REPORT.txt)
**Preregistered letter: GO** (c = 0.5: cond1 reversal True, cond2 channel conflict True, Kendall 0.673).
**Substantive verdict: not convincing; the GO does not justify the GPU replay.**
- cond1 is met only by PO_LR_ALL > A0X. A0X is DOCO with extra logging (H identical to the reference, CVaR10 -0.16), so the
  "reversal" says that an arm identical to the reference has no paired dispersion: a property of CVaR of a paired
  difference, not of harmful updates. The 3-seed PO_LR vs PS_LR reversal fails (2/3 seeds).
- Exploratory null check (not preregistered): DOCO seed 2 / seed 3 vs DOCO seed 1 on identical samples give CVaR10 -3.80 /
  -2.23 and conflict rates 49.6 / 50.8%, the same range as SS (-2.46), SS10 (-2.97), PO_LR (-4.55), PO (-4.81). CVaR10 and
  the conflict rate are dominated by seed noise; only ML (-12.67), PO_LR_DP10 (-10.27) and PO_LR_DP20 (-19.39) clearly exceed
  it, and H already ranks those last.
- cond2 (PO_LR: Net_K +0.33, Net_U -0.98 at matched coverage; Net_U negative in all 3 seeds: -0.98 / -0.20 / -1.87) is real
  but already visible in the ACC / AUROC pair (PO_LR energy AUROC below DOCO energy on Places), so it is not information
  hidden from the existing metrics, only from H alone.
Conclusion: the method-level paired variant adds little beyond reporting ACC and AUROC separately, and its tail statistics
need a seed-noise null to mean anything. Per-update OS-UR (identical next-batch probe, replay) remains untested; this
result neither supports nor rules it out. Any further metric work must include the seed-noise null in its rule.
