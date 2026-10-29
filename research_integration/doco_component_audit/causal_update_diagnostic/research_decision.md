# Research decision — matched causal prompt-update diagnostic

Date: 2026-10-19. Protocol: `protocol_frozen_v2.json` (v2, frozen pre-run;
supersedes the stopped v1 estimator-gate contract — see `contract_flaw_report.md`).

## Verdict (frozen gates)

**SUPPORTS_ADAPTATION_HARM** — under gaussian_noise sev5 / seed 1, DOCO's
selection-conditioned update-set composition measurably harms prompt updates
relative to the true shifted-known counterfactual, independent of inference-
branch reassignment (native mask held fixed for routing/merging in both arms).

## Key evidence (single stream; practical criteria, not significance tests)

- R1 (merged, UORACLE − gateD): AUROC-energy **+2.53 pt**, AUROC-entropy
  +1.86 pt, H-energy +0.45 pt, ACC −1.02 pt → cross_R1 (AUROC-energy ≥ +1.0).
- R2 (fixed probe, final position 155, UORACLE − CONTROL replay):
  AUROC-energy **+2.82 pt**, H-energy **+1.68 pt**, ACC +0.96 pt → cross_R2,
  no neg_R2. Probe validity PASS (CONTROL replay bitwise = gateD: logits
  max|diff| 0.0, final prompt l2 rel delta 0.0; probe stream identical).
- Counterfactual quality itself is not uniformly better on every readout
  (merged ACC −1.02 pt; known-sample margins slightly lower) — the harm
  channel is known/unknown score separation (AUROC), diluted in H by the
  ACC trade-off.

## What this establishes / does not establish

- Establishes: the update set, not only the inference branch assignment,
  is a causal locus of DOCO behavior under this protocol; oracle update-set
  composition improves discrimination-based metrics consistently from batch
  38 onward on a branch-independent probe.
- Does not establish: any deployable method (counterfactual needs labels);
  generality beyond gaussian_noise sev5 / seed 1; statistical significance;
  that the harm magnitude exceeds the +1.0 H-energy practical bar on merged
  outputs (it does not; it clears it on AUROC-energy and on the probe).

## Status and stopping

Budget exhausted as planned (smoke + 2 full runs). Diagnostic stops here:
no method proposal, no sweeps, no SSRA/SCDC, no further cells/seeds, per
`protocol_frozen_v2.json` exclusions. Originals (`imagenet/…`) re-verified
unmodified after runs (SHA256 match).

## Recommended next step (out of scope of this diagnostic; requires new approval)

None under current authorization. If the project continues, the natural
follow-on is a deployable proxy for update-set composition that improves
AUROC without oracle labels — a new proposal, not part of this contract.
