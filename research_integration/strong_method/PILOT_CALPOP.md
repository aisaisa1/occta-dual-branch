# CALPOP: calibration-population replay (composition decomposition + composition-balanced K2 + mu_src probe)

Frozen 2026-12-04, committed before any CALPOP number was computed. CPU only, RTX 3060 stored logits, IN-C sev 5 (dev),
6 OOD streams x 15 domains x seeds 1-3, A3 protocol of PILOT_PACE_ABL.md (F = PO_LR trajectory fixed at r = 0.50; other
ratios by `sub_index`, same rng; `used` subsampled with the same index). Code:
`research_integration/strong_method/diag/calpop.py`. LAION-C and the RTX 5080 not touched. Replay only: the prompt
trajectory is not changed; f = (L - b) W^+ (pre-head feature, as in every K2 replay).

## Questions
1. Decomposition: is the effect of the K2 population set by its known/unknown COMPOSITION rather than its size?
   (A1 has routed / rejected / oracle-known at r 0.50 only; here all A3 ratios plus the WHOLE true-unknown population.)
2. Composition-balanced K2: EMA moments of the routed set R_t (`used`) and of the rejected set U_t estimated SEPARATELY,
   then combined with a FIXED weight lambda, so the calibration composition no longer follows the stream ratio r:
   mu = l mu_R + (1-l) mu_U;  sd = sqrt(l sd_R^2 + (1-l) sd_U^2 + l (1-l) (mu_R - mu_U)^2)  (mixture identity).
3. Mechanism probe: where does the ID score s = lse(logits) of the calibration target mu_src fall relative to the
   known / unknown score distributions (raw F, and after each calibration)?

## Calibrator (per batch of 64, EMA 0.9 on mu and sd, sd = std + 1e-6, update only if the subset has >= 2 samples, state
updated before the transform, whole batch transformed: f~ = (f - mu) / sd * sd_src + mu_src)
- **none**; **K-all** (whole batch = K2); **K-rk** (routed, label-free); **K-ru** (rejected, label-free);
- **K-orc** (true knowns, ORACLE); **K-unk** (all true unknowns, ORACLE);
- **BAL-l**, l in {0, 0.25, 0.5, 0.75}: separate EMA states for R and U (each updated only if >= 2), combined as above;
  if only one state exists yet, that state is used; if none, identity. BAL-0 differs from K-ru only through the fallback.
- **Primary arm: BAL-0.5** (fixed before any number). Others descriptive.
PACE fusion as PILOT_PACE_ABL: class (logsm V + logsm D)/2, score Z(lse V) + Z(lse D), RunningZ per arm. Configs PACE
(primary) and FK (F+K2, ViT only).

## Logged
ACC / AUROC / H per arm, dH vs K-all (wins / 90, Wilcoxon); unknown share of R and U per ratio; probe: s(mu_src),
mean s known / unknown, fraction of known and of unknown with s > s(mu_src), raw and per arm (FK logits).

## Gate
none and K-all reproduce logs/pilot_pace_abl.json at every ratio (A1 at r 0.50, A3 otherwise), and K-rk / K-ru / K-orc
reproduce A1 at r 0.50; PACE and FK ACC / AUROC / H to 1e-6. Gate FAIL -> nothing else is reported.

## Decision (PACE, primary arm BAL-0.5; thresholds not moved after any number)
GO (to an RTX 5080 confirmatory spec, IN-C + LAION-C, 3 seeds) iff
  (a) r 0.10 (where K2 fails, K-all - none -0.19): BAL-0.5 - K-all >= +0.30 H with >= 60/90 wins;
  (b) r 0.50: BAL-0.5 - K-all >= -0.10 H;
  (c) r 0.90: BAL-0.5 - K-all >= -0.10 H.
Otherwise NO-GO; K2 stays. If another BAL-l passes while BAL-0.5 fails, it is reported as exploratory only and needs a
new frozen spec. Question 1 and 3 are descriptive (no decision).
