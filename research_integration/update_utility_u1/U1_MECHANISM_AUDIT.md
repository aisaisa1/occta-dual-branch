# U1 Mechanism Audit

## Scope and integrity

This is an offline, paired audit of completed `results/u1_003`. It did not load
a model, run inference, use a GPU, alter native DOCO, or modify the result tree.
The input tree fingerprint was identical before and after analysis: 210 files,
2,501,649 bytes, SHA-256
`c35b12efc228bbc26349012374eca08cd7b2ccf72d59514d92fb448ec24aaecb`.

Pairing is exact by stream, domain, and batch position. Preflight already
established identical sample order across arms. This audit covers 63 paired
domain contrasts (U1/U2/U3 versus U0) and 9,828 paired batch contrasts.

## Confirmed observations

### Paired domain outcomes

Mean paired deltas versus U0 are in percentage points. `wins` is the number of
domains with a strictly positive paired delta.

| stream | arm | dH(E) | H wins | dACC | ACC wins | dAUROC-E | AUROC wins |
|---|---:|---:|---:|---:|---:|---:|---:|
| ImageNet-C (15) | U1 | -0.410 | 4/15 | +0.626 | 10/15 | -2.015 | 1/15 |
| ImageNet-C (15) | U2 | -0.293 | 2/15 | -0.638 | 3/15 | +0.348 | 10/15 |
| ImageNet-C (15) | U3 | -0.342 | 4/15 | -0.455 | 4/15 | -0.103 | 7/15 |
| LAION-C (6) | U1 | -1.403 | 1/6 | -1.506 | 1/6 | +1.940 | 6/6 |
| LAION-C (6) | U2 | -2.592 | 2/6 | -2.350 | 0/6 (2 ties) | -0.498 | 2/6 |
| LAION-C (6) | U3 | -0.604 | 2/6 | -0.604 | 2/6 | -0.569 | 2/6 |

The paired signs confirm the aggregate result: no intervention improves mean
H(E). The trade-offs are not uniform. U1 mostly raises ImageNet-C ACC while
lowering AUROC-E, but raises LAION-C AUROC-E in every domain while lowering ACC
in five of six. U2 raises ImageNet-C AUROC-E in 10/15 domains but lowers ACC in
12/15. LAION-C U2 losses concentrate in the four middle domains
(`vertical_lines` through `geometric_shapes`); `mosaic` and `sticker` have small
positive H(E) deltas. U3's largest ImageNet-C H(E) loss is `frost` (-2.285 pt).

These are paired descriptive results, not significance tests.

### Effective update sets

Composition is algebraically identifiable from the arm definitions and trace
counts. Values are means per batch; unknown percentage is over selected samples.

| stream | arm | selected | selected known | selected unknown | unknown % | skipped |
|---|---:|---:|---:|---:|---:|---:|
| ImageNet-C | U0 | 30.79 | 21.00 | 9.79 | 31.8% | 0/2340 |
| ImageNet-C | U1 | 21.26 | 21.26 | 0.00 | 0% | 0/2340 |
| ImageNet-C | U2 | 42.15 | 32.00 | 10.15 | 24.1% | 0/2340 |
| ImageNet-C | U3 | 32.00 | 32.00 | 0.00 | 0% | 0/2340 |
| LAION-C | U0 | 25.87 | 14.34 | 11.53 | 44.6% | 0/936 |
| LAION-C | U1 | 14.55 | 14.55 | 0.00 | 0% | 1/936 |
| LAION-C | U2 | 43.80 | 32.00 | 11.80 | 26.9% | 0/936 |
| LAION-C | U3 | 32.00 | 32.00 | 0.00 | 0% | 0/936 |

U1 removes unknowns but preserves native false rejection of known samples. U2
admits every known sample while retaining native-admitted unknowns. U3 admits
every known sample and no unknown. Thus U2 and U3 separate unknown contamination
at a fixed known count, but not at a fixed total count. Direct mean U2-U3
contrasts are: ImageNet-C H(E) +0.049 pt, ACC -0.183 pt, AUROC-E +0.451 pt;
LAION-C H(E) -1.987 pt, ACC -1.746 pt, AUROC-E +0.072 pt. These are not clean
factorial causal effects because each arm's prompt/routing trajectory already
differs after the first update.

### Loss, gradient, and prompt diagnostics

`loss_scale_selected_over_native` is the recorded selected/native count ratio;
it is not an explicit multiplier applied to the loss. It is reported as a
geometry/size diagnostic only.

| stream | arm | mean count ratio | p05-p95 | mean raw loss | mean adapt loss | median grad | p95 grad | median prompt change |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ImageNet-C | U0 | 1.000 | 1.000-1.000 | 22.32 | 13.12 | 0.166 | 0.285 | 7.8405 |
| ImageNet-C | U1 | 0.689 | 0.545-0.833 | 22.29 | 13.76 | 0.138 | 0.241 | 7.8399 |
| ImageNet-C | U2 | 1.364 | 1.143-1.680 | 22.65 | 13.23 | 0.248 | 0.446 | 7.8414 |
| ImageNet-C | U3 | 1.027 | 0.789-1.345 | 22.78 | 13.16 | 0.236 | 0.459 | 7.8412 |
| LAION-C | U0 | 1.000 | 1.000-1.000 | 37.62 | 19.25 | 0.531 | 0.972 | 7.8414 |
| LAION-C | U1 | 0.561 | 0.387-0.728 | 38.21 | 19.19 | 0.556 | 1.018 | 7.8405 |
| LAION-C | U2 | 1.769 | 1.374-2.160 | 37.34 | 22.57 | 0.598 | 0.957 | 7.8425 |
| LAION-C | U3 | 1.292 | 0.900-1.778 | 37.51 | 20.05 | 0.580 | 0.950 | 7.8417 |

The refinement prompt-change norm is tightly concentrated near 7.84 for every
arm. Bootstrap is a separate large event: ImageNet-C prompt changes are 54.12
(U0), 55.26 (U2), and 55.23 (U3); LAION-C values are 64.28, 60.41, and 59.84.
Including bootstrap in an all-batch average would therefore obscure refinement.
Only scalar step norms were recorded; prompt vectors, directions, and
between-arm prompt-state distances are unavailable. Similar norms do not imply
similar prompt states or trajectories.

### First divergence and trajectories

U2 and U3 diverge from U0 at the first update in both streams:

| stream | arm | batch-0 selected (U0 -> arm) | count ratio | gradient (U0 -> arm) | prompt change (U0 -> arm) | first native-count divergence |
|---|---:|---:|---:|---:|---:|---:|
| ImageNet-C | U2 | 28 -> 39 | 1.393 | 0.196 -> 0.240 | 54.12 -> 55.26 | batch 1: 34 -> 31 |
| ImageNet-C | U3 | 28 -> 35 | 1.250 | 0.196 -> 0.211 | 54.12 -> 55.23 | batch 1: 34 -> 35 |
| LAION-C | U2 | 23 -> 47 | 2.043 | 0.585 -> 0.226 | 64.28 -> 60.41 | batch 1: 16 -> 15 |
| LAION-C | U3 | 23 -> 35 | 1.522 | 0.585 -> 0.544 | 64.28 -> 59.84 | batch 1: 16 -> 14 |

Losses also first differ at batch 0. The native routing count is still matched
there and first differs at batch 1, consistent with (but not proof of) a
post-update trajectory split.

Across stream quartiles, U2 remains larger than U0 throughout: ImageNet-C mean
selected-count deltas are +12.29, +12.81, +9.82, +10.55; LAION-C deltas are
+17.47, +17.93, +17.50, +18.84. U3 ImageNet-C count deltas shrink from +2.81
and +2.39 in the first half to -0.33 and -0.02 in the second half, while LAION-C
stays +5.82 to +6.47. This confirms continuing count/scale differences but not
that those differences produce the metric deltas.

### Do prompt differences align with count, scale, or gradient spikes?

Not strongly at batch resolution. On refinement batches, Pearson correlations
between absolute prompt-change delta and absolute update-count delta are between
-0.012 and +0.002. For count-ratio deltas they range from -0.038 to +0.124, and
for gradient deltas from +0.037 to +0.108. Spearman correlations are similarly
small (absolute maximum 0.049).

Using each arm/stream's refinement p95 gradient as a descriptive spike threshold
(which mechanically labels about 5% of batches as spikes):

| stream | arm | threshold | spikes | mean abs prompt delta, spike | non-spike |
|---|---:|---:|---:|---:|---:|
| ImageNet-C | U2 | 0.446 | 117 | 0.00311 | 0.00289 |
| ImageNet-C | U3 | 0.459 | 117 | 0.00284 | 0.00296 |
| LAION-C | U2 | 0.957 | 47 | 0.00361 | 0.00290 |
| LAION-C | U3 | 0.950 | 47 | 0.00285 | 0.00305 |

Only LAION-C U2 shows a modest spike/non-spike separation; U3 goes in the
opposite direction in both streams. Therefore a general gradient-spike account
is not supported by these traces. Domain-level correlations are exploratory and
unstable, especially for LAION-C (`n=6`). The largest is LAION-C U2 H(E) versus
mean gradient delta (Pearson -0.835), but the corresponding refinement
batch-level association is only +0.108 and cannot establish causation.

## Missing per-sample evidence

Reliable per-sample pseudo-label correctness cannot be reconstructed without
new inference. U1-U3 artifacts do not contain per-sample logits/predictions,
sample identities, native/effective masks, or recorded pseudo-labels. S3 can
recover U0 predictions and labels only; joining those predictions to U1-U3
aggregate counts would not recover arm-specific correctness. Batch known/unknown
composition and domain ACC are insufficient because they do not identify which
samples were selected or predicted correctly.

## Ranked falsifiable explanations

These are hypotheses ranked by consistency with the observations, not causal
conclusions.

1. **An early bootstrap trajectory split may contribute to later gaps.**
   U2/U3 change the bootstrap set and prompt at batch 0; native routing first
   differs at batch 1, after which routing and update sets are descendants of
   different prompt histories. Later scalar prompt-step norms are close, and
   their differences correlate weakly with count/scale/gradient deltas, but no
   prompt vectors were retained, so accumulated state separation is unmeasured.
   **Falsifier:** initialize all arms from an identical post-bootstrap prompt and
   FIFO state, then apply only later update-mask differences. If paired outcome
   gaps persist at similar size, bootstrap path dependence is not the main
   explanation.

2. **U2's enlarged update-set geometry is associated with poorer LAION-C outcomes.**
   U2 uses 42.15/43.80 samples per batch and count ratios 1.36/1.77; LAION-C
   adaptation loss rises from 19.25 to 22.57 and H(E) falls 2.59 pt. ImageNet-C
   domain H(E) is negatively correlated with mean count-ratio delta (Pearson
   -0.640), but this remains correlational. **Falsifier:** compare U2 with a
   pre-registered count-matched subset using the same known/unknown proportion,
   or a loss normalized to remove set-size dependence. If the gap is unchanged,
   size/geometry is not the main explanation.

3. **Composition may contribute beyond total update count.**
   U2 and U3 both admit all known samples, but U2 retains 10.15/11.80 unknowns
   per batch. U3 removes those unknowns and has a smaller H(E) deficit than U2 on
   LAION-C, yet not on ImageNet-C; U1 removes unknowns while retaining known
   false rejections and also loses H(E). **Falsifier:** at fixed total update
   count, vary only known/unknown composition with pre-registered oracle subsets.
   If paired outcomes do not track contamination at fixed count, composition is
   not the main explanation.

No proposed method or further experiment is authorized by this audit.

## Artifacts

- `mechanism_audit/paired_domain_metrics.csv`
- `mechanism_audit/paired_arm_domain_contrasts.csv`
- `mechanism_audit/paired_batch_traces.csv`
- `mechanism_audit/mechanism_summary.csv`
- `mechanism_audit/first_divergence.csv`
- `mechanism_audit/trajectory_windows.csv`
- `mechanism_audit/trajectory_associations.csv`
- `mechanism_audit/gradient_spikes.csv`
- `mechanism_audit/audit_manifest.json`

**STOP.**
