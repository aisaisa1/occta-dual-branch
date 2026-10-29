# DOCO Distance/Scoring Ablation — CPU Diagnostic

Status: **complete; STOP before closed-loop/GPU benchmark.**

Inputs were the validated S3 and D1 caches only. No model was loaded, no GPU was used,
and no baseline or previous result was modified.

## Cache audit

Every inspected cache contains `max_cos`, logits, labels, `id_mask`, batch indices, and
`route_src_per_batch`. No cache contains raw routing feature vectors or the prototype/head
matrix. Therefore:

| score | availability | interpretation |
|---|---|---|
| native cosine | valid cached routing score | deployable diagnostic; native route reference |
| normalized squared Euclidean | valid equivalence control `2(1-cos)` | exactly rank-equivalent to cosine under normalization |
| raw Euclidean | unavailable | requires raw feature + prototype capture |
| MaxLogit | available from cached logits | post-update/final-output diagnostic only |
| Energy | available from cached logits | post-update/final-output diagnostic only |

`cache_audit.csv` contains the per-domain field audit and route-source values. D1 adapted
caches report prompted route features; FRZ caches report raw route features. The cached
logits are not a pre-update raw readout and must not be used as a router in this result.

## Score and boundary protocol

All score methods use the same samples, batch order, FIFO 512, and causal per-batch KMeans
K=2 mapping. Higher score means more OOD. Cluster mapping is label-free: the lower score
cluster is ID. AUROC_route measures score ranking against labels; FR_S/FA_U/balanced accuracy
measure the resulting KMeans boundary. This separates ranking quality from threshold quality.

The normalized squared-Euclidean control reuses the cosine route mask because it is an affine,
strictly monotone transform. It therefore must have the same boundary metrics and nearly
identical AUROC, up to floating-point ties.

## D1 paired V-NAT/V-NRM results

| arm | stream | score | AUROC_route | FR_S | FA_U | balanced accuracy |
|---|---|---|---:|---:|---:|---:|
| V-NAT | ImageNet-C | cosine | 0.7291 | 0.3430 | 0.3120 | 0.6725 |
| V-NAT | ImageNet-C | Energy | **0.8133** | 0.2501 | 0.2687 | **0.7406** |
| V-NAT | ImageNet-C | MaxLogit | 0.7945 | **0.1657** | 0.4389 | 0.6977 |
| V-NAT | LAION-C | cosine | 0.5649 | 0.5546 | 0.3539 | 0.5457 |
| V-NAT | LAION-C | Energy | **0.6102** | 0.5605 | **0.2834** | **0.5781** |
| V-NAT | LAION-C | MaxLogit | 0.5899 | 0.4041 | 0.4732 | 0.5613 |
| V-NRM | ImageNet-C | cosine | 0.7419 | 0.3248 | 0.3104 | 0.6824 |
| V-NRM | ImageNet-C | Energy | **0.8176** | 0.2326 | **0.2763** | **0.7455** |
| V-NRM | ImageNet-C | MaxLogit | 0.8017 | **0.1538** | 0.4420 | 0.7021 |
| V-NRM | LAION-C | cosine | 0.5722 | 0.5420 | 0.3565 | 0.5507 |
| V-NRM | LAION-C | Energy | **0.6113** | 0.5606 | **0.2779** | **0.5808** |
| V-NRM | LAION-C | MaxLogit | 0.5952 | 0.4067 | 0.4648 | 0.5642 |

The complete 252-domain table is `results/ablation_001/per_domain.csv`; macro tables are
in `macro.csv`. D-NAT/D-NRM and all S3 streams are included there as optional DINO/native
diagnostics.

## Ranking versus boundary

- **Energy** is the leading V-NAT/V-NRM ranking score on both streams and also gives the
  best balanced accuracy after KMeans.
- **MaxLogit** can produce lower FR_S, but its FA_U is substantially higher; this is a
  boundary operating-point trade-off, not uniformly better ranking.
- **Cosine** and normalized squared Euclidean are the same ranking/boundary control by
  construction.
- The apparent Energy/MaxLogit advantage is not a valid deployable-router result because
  their logits are final/post-update outputs. It is a diagnostic signal only.

## Domain-level and parity artifacts

- `per_domain.csv`: AUROC_route, known/unknown score distributions, FR_S, FA_U, balanced
  accuracy, admission rate, and CPU runtime per domain/score.
- `cache_audit.csv`: feature availability and route-source audit.
- `parity_failures.csv`: cosine replay agreement against recorded native `id_mask`.
- `summary.json`: scope and availability summary.

Cosine replay is the native parity control. Because the cache does not retain the exact
in-memory score tensor and cluster state, cache reconstruction can differ at boundary ties;
those failures are reported rather than hidden. No alternate score was inserted into a
live DOCO loop.

## Minimal capture required next

See `MINIMAL_CAPTURE_PLAN.md`. A valid raw-Euclidean or pre-update-logit ablation needs,
from the same forward before update: raw routing features, prototype/head matrix, exact
native score, FIFO state hash, cluster centers, and final native mask. The capture must
remain passive and first pass the exact cosine parity gate.

## Recommendation

For a future controlled closed-loop experiment, **Energy is the highest-priority candidate
for V-NAT/V-NRM**, based on diagnostic ranking and boundary results. It is not approved for
closed-loop use yet because the available logits are post-update. Raw Euclidean is not
ranked until the minimal capture exists. No full GPU benchmark or closed-loop run was started.
