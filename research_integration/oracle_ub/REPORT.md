# UB-E2 report: oracle upper bound of the P1 update path on blur — decision CLOSE

Protocol frozen before outcomes: `PROTOCOL.md`. Raw: `trials/<domain>/{run_state.json,steps.csv,evals.csv,probe_outputs.npz}`.
Analysis: `UB_ALL_RUNS.csv` (every arm × checkpoint), `UB_PAIRED_BOOTSTRAP.csv` (all pairs, primary endpoint),
`UB_DECISION.json`. Commands:

```powershell
$py = 'C:\Users\s2\cl try\DOCO\reproduction_setup\.runtime\mamba\envs\doco\python.exe'
& $py -B -m research_integration.oracle_ub.run_ub --domain glass_blur
& $py -B -m research_integration.oracle_ub.run_ub --domain defocus_blur
& $py -B -m research_integration.oracle_ub.summarize_ub
```

## Validity (all gates PASS)

- `imagenet/method/doco.py` unchanged; arms are runtime hooks only.
- NONE reproduces cached P1 logits and routing **bitwise** on every window batch (20/20 glass, 20/20 defocus) and
  on the 20-batch defocus prefix.
- All arms used the native P1 routed-ID set of each batch (glass 561 routed: 358 known / 203 unknown; defocus 566: 383 / 183).
- Realised live step norm vs NONE: max relative deviation 0.18% (glass), 0.16% (defocus); every step ≈ 7.84
  (fresh AdamW per batch ⇒ first Adam step ≈ lr·sign(g)).
- Probe: 1,024 images per domain (glass 500 known/524 unknown; defocus 496/528), disjoint from the window and between domains.
- Runtime ≈ 9 min per domain, peak 4.3 GiB.

## Primary endpoint (after 20 window steps), paired stratified bootstrap, B = 10,000

| Comparison | Scope | ΔH | ΔACC | ΔAUROC | ΔFA_U |
|---|---|---:|---:|---:|---:|
| ORACLE-CE − NONE | defocus | +0.016 [−0.004, +0.037] | +0.040 [+0.012, +0.069] | −0.028 [−0.046, −0.010] | −0.099 [−0.131, −0.066] |
| | glass | +0.012 [−0.009, +0.032] | +0.026 [−0.002, +0.054] | −0.017 [−0.040, +0.005] | −0.053 [−0.092, −0.017] |
| | **macro** | **+0.014 [−0.000, +0.028]** | +0.033 [+0.014, +0.052] | −0.023 [−0.037, −0.009] | −0.076 [−0.101, −0.052] |
| ORACLE-ID − NONE | macro | −0.045 [−0.060, −0.030] | −0.005 [−0.025, +0.014] | −0.112 [−0.129, −0.095] | −0.116 [−0.140, −0.092] |
| NONE − FROZEN | defocus | −0.019 [−0.035, −0.003] | −0.024 | −0.007 | +0.025 |
| | glass | +0.111 [+0.083, +0.140] | +0.134 | +0.025 | −0.034 |
| ORACLE-CE − FROZEN | defocus | −0.003 [−0.021, +0.015] | +0.016 | −0.035 | −0.074 |

**Decision (fixed criterion: macro ΔH ≥ +0.030 and CI lower bound > 0): not met.** Macro ΔH = +0.0138,
95% CI [−0.0005, +0.0278]; even the CI upper bound is below 3 pp. → **Update path closed for blur.**

## Absolute H on the probe at every checkpoint (all runs)

| Domain | Arm | 0 | 1 | 5 | 10 | 20 |
|---|---|---:|---:|---:|---:|---:|
| defocus | NONE | .6818 | .6668 | .6713 | .6663 | .6633 |
| defocus | ORACLE-CE | | .6699 | .6490 | .6684 | .6792 |
| defocus | ORACLE-ID | | .6680 | .6393 | .6322 | .6221 |
| defocus | FROZEN | | .6818 | .6818 | .6818 | .6818 |
| glass | NONE | .5043 | .5267 | .5738 | .5925 | .6151 |
| glass | ORACLE-CE | | .5113 | .5483 | .5811 | .6267 |
| glass | ORACLE-ID | | .5016 | .5444 | .5340 | .5664 |
| glass | FROZEN | | .5043 | .5043 | .5043 | .5043 |

Intermediate checkpoints are descriptive. At steps 5 and 10 ORACLE-CE is *below* NONE in both domains.

## What the result says

1. **Little headroom over native.** With true labels on exactly the routed samples, the same step budget and
   the same prompt parameterisation, H improves by only ~1.4 pp over native P1 and the gain is not
   distinguishable from zero. A label-free replacement for the DOCO update cannot be expected to exceed this.
2. **The oracle trades AUROC for ACC.** CE raises known ACC (+3.3 pp, CI > 0) but lowers entropy-AUROC (−2.3 pp, CI < 0).
   Sharper predictions also sharpen unknowns. Because H is the harmonic mean, the two largely cancel.
3. **FA_U drops under the oracle (−7.6 pp)** but FR_S rises (defocus +6.0 pp), so routing is not uniformly better.
   It mostly becomes more conservative.
4. **Entropy minimisation on the routed set (ORACLE-ID) is clearly harmful** (H −4.5 pp, AUROC −11 pp), so the most
   common label-free alternative objective is worse than DOCO's statistic-alignment loss here.
5. **Defocus: adaptation itself does not help in this window.** Native P1 is below FROZEN (−1.9 pp H, CI < 0), and
   even ORACLE-CE only returns to the frozen level (−0.3 pp). Glass is the opposite: native adaptation is worth +11 pp,
   and the oracle adds just +1.2 pp on top.
6. The oracle gradient is nearly orthogonal to DOCO's (mean cosine 0.05 glass, 0.02 defocus). The arms therefore really
   took different directions, and the small difference in H is not because the directions were the same.

## Scope and limits

- The bound is for **this update structure**: prompt-only, one fresh AdamW step (lr 0.1) per batch, native routed set,
  20 consecutive batches. It does not bound changes to parameters, step count, learning rate, or routing.
- CE is the label oracle for ACC, not for H. An oracle that optimises AUROC as well could score higher. It would
  then also need ID/OOD labels, a further step away from anything deployable.
- One seed, one OOD stream (Places365), one trajectory per arm. The CI covers probe sampling only, not training variance.
- Inherent to P1: the state entering glass had adapted on defocus-corrupted views of the glass-probe identities.
  This applies to all arms equally.
- Step 2 was not run.
