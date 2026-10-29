# C2 Report: Local-Support Routing Diagnostic for DOCO

**Verdict: NO-GO** (pre-registered gate for the primary arm `knn_mean_k3`: 4 of 7 checks fail).

Date: 2026-10-27. All phases ran CPU-only (`cuda_used: false`), no model loading, no
GPU training, no closed-loop adaptation. This document is the required STOP point for C2.

---

## 1. Objective and scope

Chronologically replay native DOCO routing on the 12 S3 continuation streams using cached
scores only, and compare the native centroid assignment against label-free local-support
assignment rules computed from the *same* native per-batch KMeans K=2 clustering of the
FIFO pool:

| arm | rule (label-free) |
|---|---|
| `native_centroid` (reference) | `km.predict` -> smaller-center cluster is ID (native, doco.py:94-113) |
| `nearest_member_k1` (pre-registered primary candidate family) | cluster of nearest pool member, self excluded |
| `knn_mean_k3` (**pre-registered primary arm**) | smaller mean distance to 3 nearest same-cluster members |
| `knn_mean_k5` | same with k=5 |
| `edge_midpoint` | threshold at midpoint between cluster edges `(max_low + min_high)/2` |
| `quantile_edge_q90_q10` | threshold at midpoint of robust edge quantiles `(Q90(low) + Q10(high))/2` |

Ground-truth labels are used **only** for evaluation metrics and control diagnostics, never
for routing, cluster mapping, thresholding, or arm selection. The primary arm and all gate
constants were fixed a priori in `run_c2.py` before any result existed; no arm was picked
post hoc (secondary arms are reported as context only and cannot produce a GO).

## 2. Commands and environment

```powershell
$env:PYTHONDONTWRITEBYTECODE='1'
$py = 'reproduction_setup\.runtime\mamba\envs\doco\python.exe'

# Phase 1 - exact native parity
& $py -B -m research_integration.clustering_c2.run_c2 --phase parity
# Phase 2 - full replay (all arms x FIFO sizes)            [elapsed 2888 s]
& $py -B -m research_integration.clustering_c2.run_c2 --phase full
# Phase 3 - per-batch degeneracy audit (native FIFO)       [elapsed 972 s]
& $py -B -m research_integration.clustering_c2.run_c2 --phase batchaudit
```

Environment (recorded in every summary): Python 3.9.23, Windows 10, numpy 1.22.4,
torch 2.0.1+cu117 (imported but CUDA never used), scikit-learn 1.0.1.

## 3. Inputs and prerequisites (verified, nothing assumed)

- S3 root `D:\DOCO_CONTINUAL_ROUTING_AUDIT`: **12 streams** (6 `imagenet_c_*`, 6 `laion_c_*`),
  **126 domains**, **126 caches** (`cache/<domain>_cache.npz`), **12** `boundary_log.jsonl`.
- `missing: []` (script exits with code 2 if anything is absent).
- 1,257,984 samples total (9,984 per domain), 19,656 batches of 64.
- C1 utilities reused via import (`load_s3_streams`, `labels_metrics`, `oracle_threshold`,
  `write_csv`); no C1 / PR3 / S3 / native artifact was modified.

## 4. Native contract verification (mirror of `imagenet/method/doco.py:75-113`)

- Scores: `ood_scores = (1 - max_cos) * 100` in torch float32 (`score_arrays`).
- FIFO: `deque(maxlen=512).extend(current)` **before** the KMeans fit, so the current batch
  is inside the fit set; pool state carried across domains within a stream.
- `KMeans(n_clusters=2, random_state=0, n_init=10)`; flip when `centers[0] > centers[1]`;
  `id_mask` = smaller-center cluster (= `argmin` center).
- FIFO state reconstruction verified against S3 `post_domain.ood_pool_sha256`
  (float64 `ascontiguousarray` bytes -> SHA-256): **126/126 match**, 0 mismatch.
- Independent cross-check: S3 `routing_results.csv` reports mean `balanced_accuracy 0.6440`
  and `routing_auroc 0.6915` over its 126 rows - identical to this replay (Section 9).

## 5. Phase 1 - exact native parity (the masking prerequisite)

| check | result |
|---|---|
| exact mask equality vs recorded `id_mask` | **126 / 126 domains** |
| min per-domain agreement | **1.0** (zero non-exact domains) |
| reconstructed pool SHA-256 vs boundary log | **126 / 126 match**, 0 mismatch, 0 unavailable |
| failures | 0 |
| elapsed | 983.3 s |

Because parity is exact on **every** domain, the "parity-matched subset" and the
"all domains" subsets are identical (both rows appear in `macro.csv`, both labeled).

## 6. Phase 2 - full replay results

All numbers below are macro means over all 126 domains (`scope=ALL`, `subset=all_domains`,
from `macro.csv` / `summary.json`). Native reference: FR_S 0.3930, FA_U 0.3191,
balanced accuracy 0.6440, admission rate 0.4630.

### 6.1 Overall (ALL domains)

| arm | bal acc | ΔBal | ΔFR_S | ΔFA_U | recovered S | new U | rec. precision | rec. recall | ΔBal>0 domains |
|---|---|---|---|---|---|---|---|---|---|
| native_centroid | 0.6440 | 0 | 0 | 0 | - | - | - | - | - |
| nearest_member_k1 | 0.6439 | -1.67e-05 | -7.95e-06 | +4.13e-05 | 212 | 215 | 0.496 | 0.00086 | 39.7% |
| **knn_mean_k3 (primary)** | 0.6439 | **-4.29e-05** | +1.75e-05 | +6.84e-05 | **243** | **275** | **0.469** | **0.00098** | **37.3%** |
| knn_mean_k5 | 0.6439 | -4.53e-05 | +6.36e-06 | +8.43e-05 | 289 | 335 | 0.463 | 0.00117 | 35.7% |
| edge_midpoint | 0.6440 | -7.95e-07 | +1.59e-06 | 0 | 0 | 0 | - | - | 0.0% |
| quantile_edge_q90_q10 | 0.6440 | +7.47e-05 | -2.39e-03 | +2.24e-03 | 2,179 | 2,104 | 0.509 | 0.00881 | 50.0% |

Secondary context only (post-hoc arms cannot satisfy the gate): the quantile arm trades
+0.22 pp FA_U for -0.24 pp FR_S, netting +0.007 pp balanced accuracy while recovering
0.88% of native false rejections.

### 6.2 Per benchmark

| benchmark | arm | bal acc | ΔBal | ΔFA_U | recovered | new U | rec. P | rec. R |
|---|---|---|---|---|---|---|---|---|
| imagenet_c | native | 0.6913 | 0 | 0 | - | - | - | - |
| imagenet_c | knn_mean_k3 | 0.6912 | -1e-05 | +1e-04 | 179 | 198 | 0.475 | 0.0012 |
| imagenet_c | quantile | 0.6914 | +1e-04 | +8e-04 | 1,061 | 1,001 | 0.515 | 0.0073 |
| laion_c | native | 0.5257 | 0 | 0 | - | - | - | - |
| laion_c | knn_mean_k3 | 0.5256 | -1e-04 | +1e-04 | 64 | 77 | 0.454 | 0.0006 |
| laion_c | quantile | 0.5257 | +1e-04 | +5.9e-03 | 1,118 | 1,103 | 0.503 | 0.0110 |

(The `edge_midpoint` arm equals native on both benchmarks; nearest/knn5 track knn3.)

### 6.3 Per stream (ΔBal vs native, `all_domains`)

| stream | nearest | knn3 | knn5 | edge | quantile |
|---|---|---|---|---|---|
| imagenet_c_inaturalist | -0.00007 | -0.00009 | -0.00011 | 0 | +0.00010 |
| imagenet_c_ninco_ood_classes | +0.00010 | +0.00001 | +0.00008 | 0 | +0.00011 |
| imagenet_c_places365 | +0.00003 | -0.00002 | +0.00001 | 0 | -0.00002 |
| imagenet_c_ssb-hard | +0.00001 | +0.00001 | -0.00005 | 0 | +0.00017 |
| imagenet_c_sun | -0.00000 | -0.00012 | -0.00006 | -0.00001 | -0.00002 |
| imagenet_c_textures | +0.00002 | +0.00009 | +0.00007 | 0 | +0.00017 |
| laion_c_inaturalist | +0.00008 | -0.00005 | -0.00007 | 0 | -0.00002 |
| laion_c_ninco_ood_classes | -0.00007 | +0.00005 | +0.00003 | 0 | -0.00022 |
| laion_c_places365 | -0.00017 | -0.00015 | -0.00018 | 0 | +0.00057 |
| laion_c_ssb-hard | -0.00007 | -0.00015 | -0.00015 | 0 | +0.00010 |
| laion_c_sun | -0.00030 | -0.00018 | -0.00035 | 0 | -0.00010 |
| laion_c_textures | -0.00003 | -0.00012 | -0.00010 | 0 | -0.00003 |

No stream gains exceed +0.06 pp; every stream-level effect is numerical noise relative to
gate constant +0.5 pp. The quantile arm's FA_U cost concentrates on laion_c streams
(ΔFA_U +0.005 to +0.007).

### 6.4 Per-domain distributions (126 domains)

| arm | mean ΔBal | min | max | frac(ΔBal>0) | mean agreement vs native |
|---|---|---|---|---|---|
| nearest_member_k1 | -1.67e-05 | -8.0e-04 | +6.0e-04 | 0.397 | 0.999346 |
| knn_mean_k3 | -4.29e-05 | -6.0e-04 | +8.0e-04 | 0.373 | 0.999202 |
| knn_mean_k5 | -4.53e-05 | -8.0e-04 | +7.0e-04 | 0.357 | 0.999047 |
| edge_midpoint | -7.95e-07 | -1.0e-04 | 0 | 0.000 | 0.999999 |
| quantile_edge_q90_q10 | +7.47e-05 | -1.8e-03 | +2.4e-03 | 0.500 | 0.995509 |

Sample-level differences vs native over 1,257,984 samples (`agreement_matrix.csv`):
nearest 823, knn3 1,004, knn5 1,199, edge **1**, quantile 5,650.

## 7. Degeneracy / threshold structure in 1D

### 7.1 Domain-level audit (`threshold_audit.csv`) - and why it fails for every arm

All 756 rows (126 domains x 6 arms) show `single_threshold = false` with >1 score flips.
This does **not** mean the rules are non-threshold: the native clustering (and therefore
its threshold) is re-fit every batch, so concatenating a domain's 156 per-batch decisions
confounds threshold *drift across batches* with rule geometry. The correct test holds the
pool fixed inside a batch - Phase 3.

### 7.2 Per-batch audit (`batch_audit_per_domain.csv`, `batch_agreement_pairs.csv`)

All 19,656 batches at native FIFO 512, 126 domains, labels never loaded, 0 failures:

| arm | frac batches single-threshold (within batch) | batches non-threshold | frac batches identical to native | mean within-batch agreement vs native |
|---|---|---|---|---|
| native_centroid | 1.0000 | 0 | 1.0000 | 1.0000 |
| nearest_member_k1 | 0.99883 | 23 | 0.9593 (800 batches) | 0.999346 |
| knn_mean_k3 | 0.99969 | 6 | 0.9496 (990 batches) | 0.999202 |
| knn_mean_k5 | 0.99985 | 3 | 0.9401 (1,178 batches) | 0.999047 |
| edge_midpoint | 1.0000 | 0 | 0.99995 (1 batch) | 0.9999992 |
| quantile_edge_q90_q10 | 1.0000 | 0 | 0.7677 (4,567 batches) | 0.995509 |

- **`edge_midpoint` is degenerate with the native rule**: identical decisions in all but one
  batch, differing by exactly **1 sample** in the entire 1.26M-sample replay (the only case
  where the gap midpoint `(max_low + min_high)/2` and the center midpoint fall on opposite
  sides of a sample).
- The local-support rules are, to within 99.88-99.99% of batches, also pure per-batch
  thresholds; the residual non-threshold batches are small (max 3 flips, worst domain
  `imagenet_c_elastic_transform_places365_sev5`: 2/156 batches).
- Worst per-domain within-batch threshold rate for any arm: 0.9872.

### 7.3 Threshold displacement (score units, `ood = (1-cos)*100`)

| arm | mean | p95 | max |
|---|---|---|---|
| edge_midpoint | 0.0000 | 0.0000 | 0.0018 |
| nearest_member_k1 | 0.0213 | 0.0384 | 0.0546 |
| knn_mean_k3 | 0.0266 | 0.0454 | 0.0614 |
| knn_mean_k5 | 0.0328 | 0.0560 | 0.1261 |
| quantile_edge_q90_q10 | 0.1425 | 0.2031 | 0.3148 |

All local-support rules are (near-)degenerate variants of the same 1-D decision boundary:
they move the native batch threshold by ~0.02-0.03 score units - comparable to the ~0.022
mean empty gap between native's highest-admitted and lowest-rejected batch samples (i.e.
about one sample-spacing around the boundary) - and the resulting mask differences are
0.07-0.10% of samples.

## 8. Ranking vs decision rule (no AUROC claim)

- `auroc_route` is computed from the cached `max_cos` only: AUC(`true_id`, ood_score)
  = 0.3085, i.e. ID-ness AUC = **0.6915**, exactly matching S3's stored `routing_auroc`
  (0.6915). It is **identical for every arm** by construction - no arm changes ranking,
  so no AUROC improvement is claimed anywhere.
- Oracle per-domain best-threshold balanced accuracy (`oracle_headroom.csv`): mean 0.6497
  vs native 0.6440 -> **mean headroom +0.0057** (median +0.0041, max +0.0363, 65% of
  domains below +0.005). Even a label-informed oracle threshold on the same score gains
  on average only ~+0.57 pp - essentially the gate's own +0.5 pp requirement. The binding
  constraint is the score's ranking (AUROC 0.6915), not the placement of the decision
  threshold.

## 9. Controls

### 9.1 FIFO size sensitivity (`fifo_sensitivity.csv`)

| FIFO | native bal acc | agreement vs recorded (native) |
|---|---|---|
| 128 | 0.6439 | 0.9731 (0 exact domains) |
| **512 (native)** | 0.6440 | 1.0000 (126 exact) |
| 1024 | 0.6441 | 0.9880 (0 exact) |

Mask-level decisions churn by 1.2-2.7% when FIFO size changes, yet macro balanced accuracy
stays within 0.0001-0.0002 of the FIFO-512 value for native (FR_S/FA_U shift by up to
0.0005; every other arm likewise stays within 0.0003 balanced accuracy of its own
FIFO-512 value) - aggregate conclusions are robust to FIFO size.

### 9.2 Contamination / geometry controls (`controls_per_domain.csv`, `controls_correlations.csv`)

Means over domains: pool unknown fraction 0.500, min cluster fraction 0.446, batches with
<15% cluster share 0.0%, mean edge gap 0.168, zero-gap batches 0.0%, |edge - centroid|
thr 0.041, |quant - centroid| thr 0.182, quantile-overlap batches 0.

Strongest correlations (n=126): quantile arm ΔFR_S vs min_cluster_frac **r=+0.705**,
ΔFA_U r=-0.623; vs |edge-centroid| r=+0.448/-0.443; vs gap r=+0.392/-0.411; vs pool
unknown fraction r=+0.345/-0.309. Local-support arms show only weak correlations
(max |r| = 0.23, e.g. nearest ΔFR_S vs min_cluster_frac r=-0.228). I.e. the only arm with
any measurable signal (quantile) is driven by cluster-balance/geometry shifts, not by
recovering shifted-known structure.

## 10. Runtime and failures

| phase | elapsed | note |
|---|---|---|
| parity | 983 s | 19,656 KMeans fits, 1 arm |
| full | 2,888 s | KMeans shared 2,542 s (3 FIFO sizes); rule time: native 62.1 s, nearest 2.1 s, knn3 19.7 s, knn5 17.5 s, edge 0.06 s, quantile 0.04 s |
| batchaudit | 972 s | 19,656 fits, 6 arms, labels never loaded |

Failure count: **0** across all phases (`failure_cases.csv` is header-only).

## 11. Pre-registered gate evaluation (primary arm `knn_mean_k3`, all_domains)

| check | required | measured | result |
|---|---|---|---|
| parity exact fraction | >= 0.992 | **1.000** | PASS |
| pool hash match fraction | >= 0.992 | **1.000** | PASS |
| macro ΔBalancedAccuracy | >= +0.005 | **-4.29e-05** | FAIL |
| macro ΔFA_U | <= +0.010 | +6.84e-05 | PASS |
| recovery precision (pooled) | >= 0.50 | **0.469** | FAIL |
| recovery recall (pooled) | >= 0.05 | **0.00098** | FAIL |
| domains with ΔBal > 0 | >= 0.50 | **0.373** | FAIL |

**Verdict: NO-GO** (`summary.json -> verdict`).

## 12. Interpretation

1. **Parity and replay fidelity are exact** (126/126 masks, 126/126 pool hashes, S3 metric
   cross-check), so the NO-GO reflects the method, not the harness.
2. **The local-support family is structurally degenerate in 1-D**: `edge_midpoint` equals
   the native centroid rule to 1 sample; nearest-member and kNN-mean rules move the batch
   threshold by ~0.02-0.03 score units and differ from native on 0.07-0.10% of samples.
   There is no decision space left for them to add value: oracle threshold headroom is
   only +0.57 pp (Section 8).
3. **Recovery is negligible**: the primary arm recovers 243 of 247,212 native false
   rejections (0.098%) while admitting 275 new unknowns (precision 0.469 < 0.5).
4. Consistent with C1 and PR3: the bottleneck is the max-cosine *ranking* (AUROC 0.6915),
   not the assignment/threshold rule.

The pre-registered secondary quantile arm (not eligible for a GO decision) is the only arm
with a nonzero effect (+0.007 pp bal, 2,179 recovered at precision 0.509) and would be a
candidate hypothesis for a fresh, pre-registered follow-up - not claimed here.

## 13. Limitations

- Replay is from cached `max_cos`/`labels`/`id_mask` only: no logits, hidden states, or
  model calls. Score arithmetic was reproduced exactly (torch float32) and validated by
  mask parity + SHA-256 pool hashes.
- KMeans determinism (`random_state=0, n_init=10`) is part of the native contract; parity
  would fail if it did not hold (it does, 126/126).
- Labels are shifted-known semantics (S) vs unknown (U); recovery metrics follow that
  definition. Labels never enter routing.
- AUROC is arm-invariant by construction (Section 8); all gains/losses are decision-only.
- FIFO-size sensitivity uses the same cached scores (no re-run at different FIFO during
  training); conclusions about metric robustness hold under all three sizes tested.

## 14. Artifacts (all under `research_integration/clustering_c2/`)

- `run_c2.py` - phases `parity | full | batchaudit`.
- `results/c2_001/summary_parity.json`, `parity_reference.csv` - Phase 1.
- `results/c2_001/summary.json` - Phase 2 gate/verdict; `per_domain.csv` (126x6),
  `macro.csv` (all/benchmark/stream x 2 subsets), `agreement_matrix.csv`,
  `threshold_audit.csv`, `controls_per_domain.csv`, `controls_correlations.csv`,
  `oracle_headroom.csv`, `fifo_sensitivity.csv`, `failure_cases.csv`.
- `results/c2_001/summary_batch_audit.json`, `batch_audit_per_domain.csv` (756 rows),
  `batch_agreement_pairs.csv` (1,890 rows) - Phase 3.
- This report: `C2_REPORT.md`.

## 15. STOP

C2 ends here: no GPU training, no closed-loop adaptation, no prompt/routing policy change,
no source artifact modified (`git status` shows only new files under
`research_integration/clustering_c2/`). Next action requires a new instruction (e.g. a
fresh pre-registered follow-up on the quantile/geometry-aware hypothesis, or a direction
that improves the score ranking rather than the threshold rule).
