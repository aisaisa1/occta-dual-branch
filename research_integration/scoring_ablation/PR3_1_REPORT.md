# PR3.1: Pre-update Capture Contract and Read-only Source Audit

Status: PASS for the isolated three-batch GPU capture smoke and read-only source-manifest audit. This is not a full benchmark or closed-loop ablation result.

## Scope and constraints

- Changed only the isolated research scripts under `research_integration/scoring_ablation/`.
- Native DOCO code under `imagenet/` was not modified.
- No feature extraction, model inference for source scoring, source-manifest modification, or labeled feature tensor creation was performed.
- Prior artifacts in `results/preupdate_smoke_001/` and `results/ablation_001/` were left unchanged.
- New outputs were written only to new paths: `results/preupdate_smoke_007/` and `results/source_candidates_audit_001.json`.

## Capture implementation

`preupdate_capture_smoke.py` now records the required per-batch state:

- `stream_id_scalar` and `domain_id_scalar`
- `batch_number`
- FIFO state before and after native mask prediction
- SHA-256 digests of FIFO state, defined as SHA-256 over contiguous little-endian float32 bytes
- native `id_mask`, `max_cos`, `ood_score`, `raw_cls`, `raw_routing_cls`, `routed_cls`, `head_weight`
- routing-time feature lineage: raw tokens on batch 0, prompted tokens after adaptation
- `pre_raw_logits` and `pre_routed_logits`

The capture wrapper only observes native calls. Native routing and adaptation remain authoritative. The smoke refuses to run if `parity.json` already exists in its output directory.

The prompted-token wrapper is guarded by active native routing state and input identity. The post-adaptation gate requires prompted tokens for batches after batch 0, so a later adaptation forward cannot be recorded as routing output.

## GPU smoke result

Command:

```text
python -B -m research_integration.scoring_ablation.preupdate_capture_smoke --output-dir research_integration/scoring_ablation/results/preupdate_smoke_007 --max-workers 0
```

Result in `results/preupdate_smoke_007/parity.json`:

- status: PASS
- mask_exact: true
- sample_order_exact: true
- max_logit_abs_diff: 0.0
- logit_diff_exact_zero: true
- n_batches: 3
- n_samples: 192
- stream_id: `imagenet_c__places365__sev5`
- domain_id: `gaussian_noise__sev5`
- routing feature source by batch: `raw`, `prompted`, `prompted`
- baseline_untouched: true
- capture_contract: instance wrappers only; native routing/adaptation untouched

Artifact inspection of all three NPZ files confirmed:

- batch 0: raw shape `(64, 197, 768)`, no prompted tokens, FIFO lengths 0 -> 64
- batch 1: raw shape `(64, 197, 768)`, prompted shape `(64, 205, 768)`, FIFO lengths 64 -> 128
- batch 2: raw shape `(64, 197, 768)`, prompted shape `(64, 205, 768)`, FIFO lengths 128 -> 192
- stream/domain IDs present in every batch
- both FIFO digest arrays present and equal to recomputed SHA-256 values for every batch

## Score readout documentation

The parity report explicitly records the readout lineage:

- cosine native: native `max_cos`-derived `ood_score`
- raw Euclidean: `raw_routing_cls` versus `head_weight`
- MaxLogit: `pre_routed_logits`, the pre-update prompted readout
- Energy: `pre_routed_logits`, the pre-update prompted readout

No alternate score affected the live route.

## Source candidate audit

Command:

```text
python -B -m research_integration.scoring_ablation.audit_source_candidates --output research_integration/scoring_ablation/results/source_candidates_audit_001.json
```

Result: `FEASIBLE_FOR_READ_ONLY_METADATA_AUDIT`.

The audit verified:

- candidate_count: 20000
- paths_exist: 20000
- paths_are_files: 20000
- unique_path_count: 20000
- unique_sample_id_count: 20000
- labels_covered: 1000
- per-class count range: 3 to 35
- label mapping mismatches: 0
- head-order versus independent TensorFlow index mismatches: 0
- head SHA-256 match: true
- independent index SHA-256 match: true
- automatic remapping: false
- selection uses model scores: false
- selection uses target labels: false
- features_extracted: false
- model_loaded: false
- candidate_manifest_modified: false

The manifest is therefore usable as a read-only candidate order with complete ImageNet class coverage and consistent class mapping. It is not by itself an accepted source set, and this audit does not create class-wise reference statistics.

## Conclusion and stop point

The PR3.1 gates required here are closed: routing-time capture has the required stream/domain and FIFO lineage, post-adaptation prompted tokens are captured with the correct shape and lineage, the three-batch native replay has exact mask/order parity and zero final-logit difference, and the source manifest passes the read-only metadata/path/coverage audit.

Stop here before full benchmarking, class-wise modeling, closed-loop adaptation experiments, or any new feature extraction.
