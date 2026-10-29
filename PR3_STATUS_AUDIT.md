# PR #3 Status Audit

Scope: read-only audit of the checked-in scoring-ablation capture implementation and
its existing artifacts. No baseline, prior artifact, benchmark, or implementation was
modified. No benchmark was run for this audit. There is no local PR #3 ref in Git; the
assessment below uses the checked-in PR #3-style files under
`research_integration/scoring_ablation/`.

## 1. Capture fields: implemented versus missing

The specification is `research_integration/scoring_ablation/MINIMAL_CAPTURE_PLAN.md`.

| Required field / constraint | Status | Evidence and qualification |
|---|---|---|
| Raw routing feature `raw_cls` | Implemented | `preupdate_capture_smoke.py:61-65`; stored in `capture/batch_*.npz` as `raw_cls` and `raw_routing_cls`, shape `[64,768]` in the inspected batch. |
| Prototype/head matrix used for cosine routing | Implemented for the smoke | `preupdate_capture_smoke.py:66`; `head_weight` is stored as `[1000,768]`. This is the classifier head weight matrix, not empirical class clusters. |
| Exact native `max_cos` | Implemented | Returned unchanged from the wrapped native `_compute_routing_features` and stored at lines 61-65. |
| Exact native `ood_score=(1-max_cos)*100` | Implemented | Stored at `preupdate_capture_smoke.py:65`; native route is not replaced. |
| Batch index | Implemented | `batch_number` is attached in memory and sample indices are stored. The serialized NPZ does not retain a separate `batch_number` field, but file order identifies the three batches. |
| Stream/domain index | Missing | The smoke hard-codes one stream/domain configuration, but no explicit stream/domain identifier is written into each capture batch or parity JSON. |
| FIFO pool state hash | Missing | `fifo_before` and `fifo_after` arrays are stored (`preupdate_capture_smoke.py:86-87`), but no hash/digest is recorded. The plan explicitly requires a state hash. |
| Final native `id_mask` | Implemented | Captured from native `_predict_id_mask` at lines 81-87 and stored. |
| FIFO `deque(maxlen=512)` | Implemented in exercised code | Native `_predict_id_mask` is called; CPU replay also uses `deque(maxlen=512)`. |
| KMeans `K=2`, `random_state=0`, `n_init=10` | Implemented in exercised code | Native call remains live; capture independently records centers with the same settings at lines 88-90. |
| Cluster-center mapping | Implemented | `cluster_centers` and `id_cluster` are stored. |
| One `model(imgs)` call per batch / passive route | Implemented for the smoke contract | `run_three_batches` calls the model once per batch; report says instance wrappers only and native routing/adaptation are untouched. |

Additional artifact issue: `prompted_tokens` in the saved NPZ is not a reliable
same-routing snapshot. In the inspected artifacts it has shapes `(36,205,768)`,
`(29,205,768)`, and `(34,205,768)` for batches whose input size is 64. The wrapper
leaves `pending` live through later adaptation forwards, so this field can be
overwritten by an ID-subset forward. The `routed_cls` and `pre_routed_logits` values
are computed inside the routing wrapper before that later overwrite, but the raw
prompted token tensor itself does not satisfy a strict same-forward capture contract.

## 2. Pre-update timing correctness

**Verdict: native score and pre-update readouts are correctly positioned for the
three-batch smoke; the serialized prompted-token field and the score choice used for
CPU MaxLogit/Energy need qualification.**

Native DOCO computes raw features, optionally loads the saved prompt and computes
prompted routing features, computes cosine/OOD score, predicts the ID mask, and only
then enters prompt adaptation (`imagenet/method/doco.py:75-123,236-280`). The wrapper
captures `raw_cls`, native score, and `pre_raw_logits`/`pre_routed_logits` inside
`_compute_routing_features`, before the current batch's adaptation. The smoke report
therefore correctly states that pre-update logits are not final merged cache logits.

The first batch has no adapted prompt and routes on raw features. Later batches route
on prompted features generated before those batches' updates. This is causally correct
for native routing. However, `evaluate_preupdate_cpu.py:57-64` evaluates MaxLogit and
Energy from `pre_routed_logits`, not strictly from `pre_raw_logits`; later batches'
values are therefore pre-update prompted readouts, not raw readouts. The capture has
both representations, but the comparison does not use the raw one for those scores.

## 3. Parity and smoke results

### Isolated pre-update smoke

Evidence: `research_integration/scoring_ablation/results/preupdate_smoke_001/parity.json`
and `capture/batch_00.npz` through `batch_02.npz`.

- Status: `PASS`
- Native mask exact: `true`
- Sample order exact: `true`
- Maximum final-logit absolute difference: `0.0`
- Batches/samples: `3 / 192`
- Baseline untouched: `true`
- Contract: instance wrappers only; native routing/adaptation untouched
- CPU native cosine replay parity in `preupdate_scores.csv`: `1.0`

This is a narrow one-domain Gaussian-noise smoke, not all-domain parity.

### Existing S3/D1 CPU replay

Evidence: `research_integration/scoring_ablation/results/ablation_001/summary.json`,
`cache_audit.csv`, and `parity_failures.csv`.

- Scope: 24 streams and 252 domains.
- Cached fields include `max_cos`, logits, labels, batch indices, and native masks.
- Cached raw routing features and prototype/head matrices: absent for the inspected
  S3/D1 caches.
- Exact cosine replay failures: `229` domains.
- Reported replay agreements are high but non-exact, including values below 0.99 in
  `parity_failures.csv`.

Thus the isolated PR #3 smoke passes, but the broader cached replay does **not** close
the plan's exact-mask parity gate. The existing report attributes this to missing exact
in-memory score/pool state and boundary/tie reconstruction; it is not evidence of
closed exact parity across the 252-domain set.

## 4. CPU scoring comparison status

**Status: diagnostic complete; no live alternate router or closed-loop result.**

Evidence: `research_integration/scoring_ablation/results/preupdate_smoke_001/preupdate_scores.csv`
and `PREUPDATE_CAPTURE_REPORT.md`.

The three-batch, 192-sample pre-update CPU replay reports:

| Score | AUROC | FR_S | FA_U | Balanced accuracy | Admission |
|---|---:|---:|---:|---:|---:|
| Native cosine | 0.7665 | 0.2959 | 0.2553 | 0.7244 | 0.4844 |
| Normalized squared Euclidean | 0.7665 | 0.2959 | 0.2553 | 0.7244 | 0.4844 |
| Raw Euclidean | 0.7569 | 0.2041 | 0.4574 | 0.6692 | 0.6302 |
| MaxLogit | 0.7463 | 0.2143 | 0.4149 | 0.6854 | 0.6042 |
| Energy | 0.7356 | 0.3265 | 0.2766 | 0.6984 | 0.4792 |

Normalized squared Euclidean is an equivalence control, not an independent method.
Raw Euclidean is available only because this new smoke captured raw features and the
head matrix; it was unavailable in the older S3/D1 caches. MaxLogit and Energy are
pre-update smoke diagnostics, but their input selection is `pre_routed_logits` as
described above. The larger `ablation_001` CPU comparison uses final/post-update
cached logits for MaxLogit/Energy and explicitly labels them diagnostic only. No
alternate score was fed into native DOCO, and no closed-loop benchmark or continual
effect is established.

## 5. Labeled source features and per-class reference statistics

**Verdict: no checked-in labeled source feature tensor or per-class reference
statistics for all 1000 ImageNet classes were found.**

Available items must not be conflated:

- The capture's `head_weight` is a frozen 1000-row classifier weight matrix
  (`[1000,768]` in the smoke). It is not a set of labeled image features, class
  centroids, or within-class covariance/reference statistics.
- `research_integration/dino_pr/head_class_order.local.json` and the mapping evidence
  establish a 1000-class output order, not feature clusters.
- `research_integration/dino_pr/source_candidates.local.json` contains 20,000 source
  image paths and labels as metadata, selected from 1,281,167 training images; it is a
  candidate manifest, not extracted feature data or a per-class statistics artifact.
- `research_integration/dino_pr/source.py:8-49` defines computation of aggregate
  source `std_mean` moments from up to 300 entropy-filtered samples. The repository
  contains no resulting feature tensor or 1000-class per-class moments from that
  routine.
- The scoring-ablation cache audit explicitly reports `has_raw_features=False` and
  `has_prototypes=False` for the S3/D1 cache set. The capture smoke is the exception
  for its frozen classifier head, not evidence of per-class feature clusters.

Therefore the answer is **no** for labeled source features or per-class reference
statistics covering all 1000 classes. There are classifier weights and class-order
metadata, plus source-image candidates and an aggregate-statistics computation path;
none is equivalent to 1000 labeled source feature clusters.

## Bottom line

PR #3 provides a passive, parity-passing three-batch pre-update capture and a CPU
diagnostic comparison. It does not yet provide the full plan contract because stream/
domain identifiers and FIFO hashes are absent, prompted-token serialization can be
overwritten after routing, and exact parity remains open for the broader 252-domain
cache replay. Raw Euclidean and pre-update score comparisons remain offline evidence
only; no alternate live method or benchmark result is established.

STOP.
