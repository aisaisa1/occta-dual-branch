# B1 Shared-Bootstrap Continual Diagnostic Report

## Status And Decision

**Complete, offline analysis only.** All 6 arm-streams and all 63 arm-domains
completed on attempt `a1`. Preflight, exact GPU smoke, checkpoint manifests,
completion markers, artifact cardinality, sample pairing, shared batch 0, prompt
continuity, and offline telemetry checks pass.

**Decision: NO-GO** for promoting B2/B3, implementing a proposed method, or
starting the 12-stream benchmark from this evidence. Shared bootstrap reduces
the previous mean ImageNet-C H(E) deficits, but it does not consistently remove
them across domains and does not generalize to LAION-C. B1 remains a completed,
descriptive mechanism diagnostic.

## Direct Answer

Shared bootstrap **partially reduces, but does not generally eliminate, the
previous H(E) deficits**:

- ImageNet-C B2: mean deficit changes from `-0.002928` in U1 to `-0.000262` in
  B1, a difference-in-differences (DID) of `+0.002666`; its 95% paired-domain
  bootstrap CI includes zero (`[-0.000884, +0.005970]`).
- ImageNet-C B3: mean deficit changes from `-0.003417` to `-0.000303`, DID
  `+0.003115`, with CI `[+0.000173, +0.006272]`.
- LAION-C B2: mean deficit changes from `-0.025915` to `-0.024327`, DID
  `+0.001588`, with a wide CI `[-0.010985, +0.016141]`; B2 still loses H(E) in
  every LAION-C domain.
- LAION-C B3: mean deficit changes from `-0.006041` to `-0.006362`, DID
  `-0.000321`, CI `[-0.013487, +0.011071]`.

This supports the limited statement that arm-specific batch-0 bootstrap
trajectories contributed to some prior ImageNet-C deficit. It does not support
a causal or stream-general claim that shared bootstrap fixes oracle admission.

## Integrity

| Check | Result |
|---|---:|
| Preflight and exact smoke | PASS / PASS |
| Completion markers | 6/6, all `a1` |
| Domain-arm units | 63/63 |
| Required per-domain artifacts | 252/252 |
| Batch rows | 9,828 |
| Sample records | 628,992 |
| Cross-arm path/index/label pairing | exact for 21/21 domains |
| Shared first batch | exact across B0/B2/B3 for both streams |
| Per-domain cardinality | 156 batches, 9,984 samples |
| Prompt continuity | exact within and across domains |
| B0 versus prior U0 | exact to floating-point roundoff |

B0 reproduces U0 exactly for ACC and to at most `1.11e-16` for AUROC-E and
`2.22e-16` for H(E). The immutable U1 fingerprint remains 210 files,
2,501,649 bytes, SHA-256
`c35b12efc228bbc26349012374eca08cd7b2ccf72d59514d92fb448ec24aaecb`.
All seven frozen native/config hashes remain unchanged.

Checkpoint hashes:

| Stream | Bytes | SHA-256 |
|---|---:|---|
| ImageNet-C | 693,527,163 | `c8d51f114a4ea8bff9a34f0c97ef41bf4b633b38c315c920c801211d922d9868` |
| LAION-C | 693,529,873 | `590bbc1c1512c28d0db899161276afc372f6e1a5d80e583aa8340bdae059aca9` |

## Aggregate Performance

Means are unweighted across the 15 ImageNet-C or 6 LAION-C domains. Delta and
win/tie/loss are paired against B0. CIs are deterministic 20,000-replicate
percentile bootstrap intervals over paired domains (base seed `20261028` with
deterministic metric offsets).

| Stream | Arm | Metric | B0 mean | Arm mean | Mean delta [95% CI] | W/T/L |
|---|---|---|---:|---:|---:|---:|
| ImageNet-C | B2 | ACC | .644244 | .639183 | -.005061 [-.009188, -.001496] | 5/1/9 |
| ImageNet-C | B2 | AUROC-E | .800535 | .808251 | +.007717 [+.002753, +.012202] | 14/0/1 |
| ImageNet-C | B2 | H(E) | .712487 | .712224 | -.000262 [-.004041, +.003356] | 7/0/8 |
| ImageNet-C | B3 | ACC | .644244 | .645580 | +.001335 [-.000881, +.003739] | 9/0/6 |
| ImageNet-C | B3 | AUROC-E | .800535 | .798298 | -.002237 [-.008822, +.004353] | 7/0/8 |
| ImageNet-C | B3 | H(E) | .712487 | .712184 | -.000303 [-.003506, +.003169] | 7/0/8 |
| LAION-C | B2 | ACC | .234609 | .211505 | -.023104 [-.037093, -.010383] | 0/0/6 |
| LAION-C | B2 | AUROC-E | .607391 | .601153 | -.006239 [-.016444, +.003087] | 2/0/4 |
| LAION-C | B2 | H(E) | .321925 | .297598 | -.024327 [-.038725, -.012311] | 0/0/6 |
| LAION-C | B3 | ACC | .234609 | .230602 | -.004006 [-.012553, +.004440] | 3/0/3 |
| LAION-C | B3 | AUROC-E | .607391 | .592064 | -.015327 [-.024275, -.006205] | 1/0/5 |
| LAION-C | B3 | H(E) | .321925 | .315563 | -.006362 [-.015226, +.004895] | 1/0/5 |

ImageNet-C B2 trades lower ACC for higher AUROC-E, leaving mean H(E) almost
unchanged. LAION-C B2 has a clear negative paired ACC and H(E) result. LAION-C
B3's main aggregate loss is AUROC-E.

## Prior U1 Comparison

Positive DID means the B1 treatment-minus-baseline difference is less adverse
than its corresponding U1 difference. These are descriptive matched-domain
comparisons, not estimates of a causal bootstrap effect.

| Stream | Arm | Metric | B1 delta | Prior U1 delta | DID [95% CI] |
|---|---|---|---:|---:|---:|
| ImageNet-C | B2 | ACC | -.005061 | -.006384 | +.001322 [-.002431, +.005329] |
| ImageNet-C | B2 | AUROC-E | +.007717 | +.003478 | +.004239 [-.001340, +.009606] |
| ImageNet-C | B2 | H(E) | -.000262 | -.002928 | +.002666 [-.000884, +.005970] |
| ImageNet-C | B3 | ACC | +.001335 | -.004554 | +.005889 [+.002577, +.009348] |
| ImageNet-C | B3 | AUROC-E | -.002237 | -.001027 | -.001209 [-.005357, +.002773] |
| ImageNet-C | B3 | H(E) | -.000303 | -.003417 | +.003115 [+.000173, +.006272] |
| LAION-C | B2 | ACC | -.023104 | -.023504 | +.000401 [-.009415, +.010884] |
| LAION-C | B2 | AUROC-E | -.006239 | -.004977 | -.001262 [-.008013, +.006594] |
| LAION-C | B2 | H(E) | -.024327 | -.025915 | +.001588 [-.010985, +.016141] |
| LAION-C | B3 | ACC | -.004006 | -.006043 | +.002037 [-.012420, +.015592] |
| LAION-C | B3 | AUROC-E | -.015327 | -.005693 | -.009634 [-.015084, -.001258] |
| LAION-C | B3 | H(E) | -.006362 | -.006041 | -.000321 [-.013487, +.011071] |

### Per-Domain H(E) Difference-In-Differences

Each cell is `B1 delta / prior U1 delta / DID`.

| Stream/domain | B2 | B3 |
|---|---:|---:|
| ImageNet-C/gaussian_noise | +.00419 / -.00354 / +.00773 | +.00441 / +.00446 / -.00006 |
| ImageNet-C/shot_noise | -.00199 / -.00026 / -.00173 | -.00030 / -.00034 / +.00004 |
| ImageNet-C/impulse_noise | -.00889 / -.00139 / -.00750 | -.00515 / -.00061 / -.00454 |
| ImageNet-C/defocus_blur | -.00243 / -.01481 / +.01238 | +.00760 / -.00206 / +.00966 |
| ImageNet-C/glass_blur | -.01177 / -.00231 / -.00945 | +.00323 / -.00957 / +.01280 |
| ImageNet-C/motion_blur | -.00244 / -.00154 / -.00090 | +.01527 / +.00313 / +.01214 |
| ImageNet-C/zoom_blur | -.00630 / -.00472 / -.00158 | +.00062 / -.00287 / +.00349 |
| ImageNet-C/snow | +.01073 / -.00106 / +.01178 | -.00021 / +.00020 / -.00041 |
| ImageNet-C/frost | +.00426 / -.00440 / +.00866 | -.01030 / -.02285 / +.01255 |
| ImageNet-C/fog | +.00229 / -.00221 / +.00450 | -.00472 / -.00379 / -.00093 |
| ImageNet-C/brightness | +.00994 / +.00782 / +.00212 | +.00411 / +.00444 / -.00033 |
| ImageNet-C/contrast | -.01324 / -.00642 / -.00682 | +.00184 / -.00665 / +.00849 |
| ImageNet-C/elastic_transform | -.00249 / -.00882 / +.00633 | -.00649 / -.00350 / -.00299 |
| ImageNet-C/pixelate | +.00763 / +.00082 / +.00681 | -.00570 / -.00314 / -.00256 |
| ImageNet-C/jpeg_compression | +.00657 / -.00109 / +.00766 | -.00877 / -.00814 / -.00064 |
| LAION-C/mosaic | -.01724 / +.00279 / -.02002 | -.01884 / +.00818 / -.02702 |
| LAION-C/vertical_lines | -.05602 / -.04424 / -.01178 | -.01690 / -.00370 / -.01320 |
| LAION-C/glitched | -.02701 / -.02902 / +.00201 | -.00241 / -.01420 / +.01179 |
| LAION-C/luminance | -.02983 / -.03868 / +.00886 | -.00310 / -.01806 / +.01496 |
| LAION-C/geometric_shapes | -.01229 / -.04651 / +.03422 | -.01483 / -.01320 / -.00163 |
| LAION-C/sticker | -.00358 / +.00018 / -.00376 | +.01791 / +.00473 / +.01317 |

Exact per-domain ACC, AUROC-E, and H(E) values and DIDs are in
`results/b1_001/analysis/paired_metrics.csv`.

## Mechanism Telemetry

Correctness is routing-time, pre-update top-1 correctness and is evaluation
only. It was not consumed by adaptation.

| Stream | Arm | Mean native/effective count | Effective/native | Selected known | Accepted-known correct | Recovered-known correct |
|---|---|---:|---:|---:|---:|---:|
| ImageNet-C | B0 | 30.79 / 30.79 | 1.000 | 68.2% | 80.7% | 33.2% |
| ImageNet-C | B2 | 31.44 / 42.16 | 1.341 | 75.9% | 80.2% | 31.5% |
| ImageNet-C | B3 | 32.09 / 32.00 | 0.997 | 99.995% | 80.1% | 31.3% |
| LAION-C | B0 | 25.87 / 25.87 | 1.000 | 55.4% | 39.6% | 9.8% |
| LAION-C | B2 | 26.16 / 43.66 | 1.669 | 73.2% | 35.7% | 8.6% |
| LAION-C | B3 | 25.76 / 31.99 | 1.242 | 99.960% | 38.6% | 9.9% |

B2 adds 34% more admitted samples than native on ImageNet-C and 67% more on
LAION-C. Recovered-known samples are much harder under the routing-time model
than native-accepted known samples, especially on LAION-C. Thus oracle-known
status does not imply a reliable pre-update prediction or a benign adaptation
example. B3's few selected unknowns come only from the deliberately shared
native batch 0. No update was skipped. Optimizer steps are matched across arms
(2,389 for ImageNet-C and 985 for LAION-C), while mean gradient norms are higher
for B2/B3 than B0.

## Prompt Trajectories

`after` is the persistent saved routing prompt; update direction uses the live
optimizer delta. Distances are L2 norms over 6,144 prompt values.

| Stream | Arm | Mean/final distance vs B0 | Early/late-quarter distance | Mean update cosine vs B0 | Early/late cosine |
|---|---|---:|---:|---:|---:|
| ImageNet-C | B2 | 166.92 / 201.56 | 112.48 / 197.22 | .153 | .123 / .162 |
| ImageNet-C | B3 | 177.31 / 208.23 | 120.07 / 203.96 | .100 | .086 / .112 |
| LAION-C | B2 | 118.65 / 164.41 | 66.16 / 156.83 | .082 | .065 / .059 |
| LAION-C | B3 | 115.89 / 162.02 | 65.53 / 153.64 | .083 | .104 / .043 |

All arms start at identical batch-0 state, then treatment prompt states show a
substantial increasing overall divergence from B0. Low positive update-direction cosine, particularly late in
LAION-C, shows that the admission interventions produce substantially different
continual trajectories rather than a small correction to native updates. This
is descriptive association; it does not isolate whether count, composition,
loss scale, or trajectory feedback causes the metric changes.

## Limitations And Remaining Confounders

- B1 has one seed and one fixed continual order; domains, not samples, are the
  paired inferential unit. The LAION-C bootstrap has only six units.
- B2/B3 use oracle labels for admission and are diagnostics, not deployable
  methods. Labels were not used for tuning or prediction targets.
- Shared bootstrap controls only the first-batch bootstrap trajectory. From
  batch 1 onward, update count, class/unknown composition, raw-feature moments,
  loss scale, gradients, prompt state, routing, and future admissions co-evolve.
- B2 and B3 do not isolate recoverability from update-count or composition
  effects. The low recovered-known correctness is correlated evidence, not a
  causal explanation.
- Per-domain B1 files retain predictions and masks but not logits/energy scores;
  ACC was independently recomputed, while AUROC-E was verified across JSON/CSV
  copies and through H(E), not regenerated from raw logits.
- Metrics and telemetry were pre-specified; the bootstrap summary was finalized
  after pilot completion and is descriptive and unadjusted for multiple metrics.

## Artifact Index

- Frozen protocol: `research_integration/update_utility_b1/B1_SPEC.md`
- Final report: `research_integration/update_utility_b1/B1_REPORT.md`
- Preflight: `research_integration/update_utility_b1/results/b1_001/preflight.json`
- Exact smoke: `research_integration/update_utility_b1/results/b1_001/smoke.json`
- Checkpoints/manifests: `research_integration/update_utility_b1/results/b1_001/checkpoints/`
- Completion markers and domain artifacts:
  `research_integration/update_utility_b1/results/b1_001/pilot/<stream>/<arm>/`
- Aggregate pilot metrics:
  `research_integration/update_utility_b1/results/b1_001/domain_metrics.csv`
- Integrity record: `research_integration/update_utility_b1/results/b1_001/analysis/integrity.json`
- Arm means: `research_integration/update_utility_b1/results/b1_001/analysis/arm_metrics.csv`
- Paired domains and all DIDs:
  `research_integration/update_utility_b1/results/b1_001/analysis/paired_metrics.csv`
- Bootstrap summaries and win counts:
  `research_integration/update_utility_b1/results/b1_001/analysis/summary.csv`
- Correctness/update telemetry:
  `research_integration/update_utility_b1/results/b1_001/analysis/telemetry_summary.csv`
- Per-batch prompt geometry:
  `research_integration/update_utility_b1/results/b1_001/analysis/prompt_geometry.csv`
- Prompt trajectory summary:
  `research_integration/update_utility_b1/results/b1_001/analysis/prompt_trajectory_summary.csv`
- Machine-readable report inputs:
  `research_integration/update_utility_b1/results/b1_001/analysis/report_inputs.json`
- Immutable comparison input:
  `research_integration/update_utility_u1/results/u1_003/`
- Immutable S3 order caches: `D:\DOCO_CONTINUAL_ROUTING_AUDIT\cache\`

No GPU work or new experiment was performed during final analysis. The analysis
ran with `CUDA_VISIBLE_DEVICES=-1` and stopped after producing the artifacts and
this report.
