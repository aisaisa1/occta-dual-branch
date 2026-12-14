# SM13 / TRIADE-MLL2, stage 2 (A13, A13-G3): confirmation, RTX 5080

T-M1 = TRIADE+DINOv2+K2 with PO_LR_MLL2 in the class branch only (run_sm12.py, no retuning). Stage 1 GO (Places365 seed 1: ΔH +0.364, 13/15, min −0.22; gates after A13-G3), stage 2 started under the A13 pre-authorisation.

Gates: G1 (T == tables_part2 'TRIADE+DINOv2+K2', all streams/seeds) max |Δ| 0.0; label sequences identical: True.

## IN-C confirmatory (5 streams × 15 domains, seed mean, 75 units; Places365 excluded as dev)

mean ΔH +0.209, CI95 [+0.141, +0.275] (cluster bootstrap over 15 stream-seed clusters, B 10000, seed 0), wins 51/75; mean ΔACC +0.336, mean ΔAUROC +0.000 → CONFIRMED-IN-C: **True** (rule: mean > 0, CI lower > 0, ≥ 45/75 wins).

| stream | s1 ΔH | s2 ΔH | s3 ΔH | seed-mean ΔH |
|---|---|---|---|---|
| textures | +0.216 | +0.228 | +0.375 | +0.273 |
| inaturalist | +0.186 | -0.005 | +0.351 | +0.177 |
| sun | +0.201 | +0.404 | +0.389 | +0.331 |
| ssb_hard | +0.147 | +0.293 | +0.163 | +0.201 |
| ninco | +0.160 | -0.067 | +0.091 | +0.061 |
| places365 (dev) | +0.364 | +0.328 | +0.201 | +0.298 |

## LAION-C (6 streams × 6 domains, seed mean, 36 units)

mean ΔH +1.544, wins 34/36, mean ΔACC +1.511; stream means: places365 +0.860, textures +1.593, inaturalist +2.976, sun +1.370, ssb_hard +0.749, ninco +1.714 → NO-HARM: **True** (rule: mean ≥ −0.10, no stream < −0.50).

Places365 (dev) seeds 1-3 mean ΔH +0.298 (not in the rule).

## Verdict: **CONFIRMED** — TRIADE-MLL2 improves TRIADE

Paper numbers are not changed by this study; if the claim holds, any change is a separate decision (protocol).

Per domain: `stage2_per_domain.csv`; verdict: `verdict.json`.
