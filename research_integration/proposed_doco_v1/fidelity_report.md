# DOCO-USAC V1 Fidelity Report

Date: 2026-10-19. Scope: implementation plus Phase A/B smoke only. No complete
Gaussian/Brightness benchmark or ablation was run.

## Implementation

- `usac_core.py`: CPU-testable frozen membership construction, exact fresh-state
  AdamW first-step representation, cosine/transfer decision map, and trust-region
  clip.
- `run_usac.py`: isolated instance-level runner with `USAC` and `FORCED_NATIVE`
  modes. It imports certified loader/capture helpers but does not modify
  `imagenet/` source files.
- `test_usac_core.py`: six CPU/unit tests.

## Frozen behavior covered

- Strict/native/expanded masks use the frozen cuts `s <= c_id`, native KMeans
  mask, and `s <= tau + 0.25*(c_ood-c_id)`.
- Nested-mask assertion is active; duplicate scores and zero KMeans separation
  fall back to native-only masks.
- Candidate direction is `d = -(g/(abs(g)+eps) + wd*p)` and candidate prompt is
  `p + lr*d`, matching fresh AdamW (`lr=.1`, `wd=.01`, `eps=1e-8`). CPU test
  against `torch.optim.AdamW` passed at `atol=2e-7`, `rtol=2e-6`.
- Transfer evaluation temporarily swaps a detached prompt and restores the
  original parameter/training mode; it does not alter the score pool, KMeans,
  optimizer, RNG, or native mask.
- Native/strict/abstain action map, trust-region clip, one source-anchor halving,
  nonfinite handling, and no-update EMA behavior are implemented.
- Bootstrap remains native 50-step DOCO. Accepted inference uses native-mask
  pre-step ID logits and post-step OOD logits; abstain uses the unchanged prompt.
- Runtime controller signature contains no labels. State reports
  `target_labels_used_by_controller: false`.

## Fidelity caveat

The smoke's two refine batches both selected `ABSTAIN` because the frozen
native transfer gate was negative. Therefore the accepted `NATIVE_STEP` and
`STRICT_STEP` controller branches were not observed in this minimal smoke;
their pure CPU decision logic is unit-tested, while accepted GPU-path coverage
requires a later approved run or a dedicated non-benchmark harness. No frozen
threshold was changed to force branch coverage.

## Source integrity

All certified source SHA256 values from `causal_update_diagnostic/protocol_frozen_v2.json`
matched after implementation and smoke. Git status shows only the new
`research_integration/proposed_doco_v1/` directory among the requested paths.
