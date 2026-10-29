# DOCO Clustering Ablation — CPU-Only

Status: **complete; STOP.** No closed-loop replay, GPU, model loading, baseline edit,
or mutation of S3/D1 results was performed.

Inputs were the validated caches in `D:\DOCO_CONTINUAL_ROUTING_AUDIT` (S3, 12 streams,
126 domains) and `D:\DOCO_D1_PILOT` (D1, 6 arms × 2 streams, 126 domains). The replay
preserved each stream's chronological domain and batch order and a causal FIFO of 512
OOD scores. All clustering decisions used only cached `max_cos` scores and past/current
scores; labels appear only in diagnostic metric calculation.

## Methods

| method | implementation | label-free mapping/fallback |
|---|---|---|
| `original_kmeans_k2` | native `sklearn.KMeans(n_clusters=2, random_state=0, n_init=10)` on FIFO 512 | lower OOD-score center = ID |
| `gmm_k2` | `GaussianMixture(K=2, random_state=0, reg_covar=1e-6)` on FIFO 512 | lowest component score mean = ID |
| `gmm_bic_k1_4` | causal GMM candidates K=1..4, lowest BIC | lowest selected-component score mean = ID; K=1 fallback admits all |
| `hdbscan_1d` | not run | unavailable in both interpreters; recorded as a failure, not installed |

`oracle_threshold_diagnostic.csv` contains a label-informed per-domain threshold upper bound.
It is diagnostic only and is not a deployment method.

## Original KMeans parity

Replay used Torch CPU float32 arithmetic for `(1 - max_cos) * 100`, preserved numpy scalar
check before interpreting alternatives.

| cache source | domains | exact mask parity | mean agreement | minimum agreement |
|---|---:|---:|---:|---:|
| S3 | 126 | 125/126 | 0.999949 | 0.993590 |
| D1 | 66/126 | 0.998811 | 0.961538 |

D1 exact parity is incomplete despite high agreement. The D1 cache retains `max_cos` and
the final `id_mask`, but not the exact in-memory native score tensor/cluster state. Boundary
ties and floating-point/cache reconstruction therefore prevent claiming exact native
reproduction for every D1 domain. The reported alternatives are cache-based diagnostics,
not a claim that a new method was inserted into DOCO.

## Pooled macro results

Metrics are diagnostic FR_S, FA_U, balanced accuracy, admission rate, and CPU clustering
time per domain. S3 and D1 are kept separate because their score distributions and arms
differ.

| source | method | FR_S | FA_U | balanced accuracy | admission rate | mean CPU s/domain |
|---|---|---:|---:|---:|---:|---:|
| S3 | original KMeans K=2 | 0.3930 | 0.3191 | **0.6440** | 0.4631 | 7.45 |
| S3 | GMM K=2 | 0.4089 | 0.3038 | 0.6437 | 0.4474 | **2.05** |
| S3 | GMM+BIC K=1–4 | 0.3429 | 0.4025 | 0.6273 | 0.5298 | 5.31 |
| D1 | original KMeans K=2 | 0.4794 | 0.2282 | **0.6462** | 0.3744 | 7.56 |
| D1 | GMM K=2 | 0.4933 | **0.2148** | 0.6460 | 0.3608 | **2.12** |
| D1 | GMM+BIC K=1–4 | 0.5029 | 0.2399 | 0.6286 | 0.3685 | 5.46 |

The full per-domain and per-arm tables are in `results/ablation_001/per_domain.csv` and
`results/ablation_001/macro.csv`. `score_fifo_audit.csv` records cosine-derived score
min/max/mean/std, original batch count, and FIFO size/final occupancy for every domain.
`oracle_threshold_diagnostic.csv` records the diagnostic threshold, FR_S, FA_U, balanced
accuracy, and admission rate.

## GMM+BIC behavior and failure cases

Across 39,312 chronological batch fits, BIC selected:

| selected K | count |
|---:|---:|
| 1 | 4,707 |
| 2 | 29,695 |
| 3 | 4,755 |
| 4 | 155 |

K=1 uses the conservative label-free fallback “all samples ID”; this explains the higher
admission and FA_U in several S3 streams and the weaker balanced accuracy. HDBSCAN was
unavailable in both the Doco and AnaNC Python environments (`hdbscan` import absent), so
there is no fabricated metric for it; 24 stream-level unavailable failures are recorded in
`results/ablation_001/failure_cases.csv`.

## D1 arm-level reading

On D1 ImageNet-C, GMM K=2 is effectively tied with original KMeans in balanced accuracy
while reducing FA_U slightly and reducing admission. On D1 LAION-C, GMM K=2 also reduces
FA_U but increases FR_S enough that the balanced-accuracy change is small or negative.
GMM+BIC is not competitive as a default: its adaptive K selection is unstable across
streams and its K=1 fallback changes the operating point substantially.

The per-domain outputs allow chronological inspection of each arm and stream. No method
was evaluated in closed loop, so this analysis cannot claim effects on prompt updates,
losses, or final ACC after changing routing.

## Class-conditional clustering assessment

Class-conditional clustering is **not yet justified as the next implementation**. The
current score-only alternatives already show that operating-point changes (FR_S/FA_U and
admission) are sensitive to the clustering rule, while exact D1 native parity is not fully
recoverable from the cache. A class-conditional method would also need a deployable class
assignment rule for target samples and an explicit unknown/OOD fallback; using true labels
would invalidate the comparison. It is suitable only as a separate controlled diagnostic
after a cache with exact routing state or a fixed offline replay contract is available.

## Recommendation

**Best ablation candidate: GMM K=2, diagnostic-only.** It is approximately balanced-accuracy
neutral to original KMeans, lowers FA_U modestly, and is materially faster on CPU. It should
not replace native KMeans yet because D1 exact parity is incomplete and no closed-loop impact
was measured. GMM+BIC is rejected as the primary candidate; HDBSCAN remains unassessed due to
missing dependency.

STOP. No proposed framework and no D2/GPU execution was started.
