# Matched causal prompt-update diagnostic — report

Question: does native selection-conditioned update-set composition cause inferior
prompt updates versus a controlled counterfactual (true shifted-known update set),
independent of direct inference-branch reassignment?

Protocol: `protocol_frozen_v2.json` (frozen pre-run; v1 mask-agreement flaw and
approved corrections in `contract_flaw_report.md` / `contract_patch.md`).
Cell gaussian_noise sev5, seed 1, 9984 samples / 156 batches, one stream.
Smoke (`smoke_results.json`) PASS before any full run. Budget: 2/2 full runs used.

## Arms and integrity (all pre-registered checks passed)

- CONTROL replay is **bitwise identical** to gateD: logits max|diff| = 0.0,
  paths/labels/id_mask/preds exact, final prompt l2 identical (rel delta 0.0).
- `train_info` sha equal across UORACLE and CONTROL, matching the A1 anchor
  (`54d566bb…`). Batch-0 native routing scores+mask bitwise equal across arms
  (intervention starts at adaptation, not routing).
- In-run logit-to-sample alignment: 312 checks/arm, max |diff| 5.4e-5,
  argmax all equal. Probe non-mutation asserted (live prompt sha before==after).
- Oracle labels entered ONLY the update mask (verified in-run);
  `update_mask == true shifted-known` on all 156 batches; CONTROL
  `update_mask == native_mask` on all batches.
- Treatment delivered: mean update set 32.0 vs native set 30.2 samples; set
  sizes differ on 91.7% of batches; mean 11.7 update-only + 9.8 native-only
  samples per batch (both directions of contamination in the native path).
- Originals (`imagenet/…`) SHA256 re-verified post-run: unmodified.
- Descriptive only (descendant of intervention, not a gate): native-mask
  agreement UORACLE vs CONTROL 88.63% (1135/9984 flipped; 155/156 batches
  <99.9%) — reproduces the pre-run divergence measurement.

## R1 — merged native outputs, UORACLE vs gateD (total effect)

| metric | gateD | UORACLE | delta (pt) |
|---|---|---|---|
| ACC | 62.500 | 61.478 | **−1.022** |
| AUROC-energy | 72.662 | 75.188 | **+2.526** |
| AUROC-entropy | 73.910 | 75.766 | **+1.856** |
| H-energy | 67.199 | 67.646 | +0.447 |
| H-entropy | 67.728 | 67.879 | +0.151 |

2791/9984 predictions flipped vs gateD. `cross_R1` = true (AUROC-energy +2.53
≥ +1.0); `neg_R1` = false. Same trade-off signature as the stage-1 oracle
routing arm: discrimination up, accuracy slightly down; H-energy sits inside
the +1.0 threshold because ACC loss dilutes it.

## R2 — fixed probe, UORACLE vs CONTROL replay (625 samples)

Validity: **PASS** (CONTROL replay bitwise-reproduces gateD; probe stream
identical across arms; position-0 pre-probe sha equal; live prompt unmutated).

Probe trajectory Δ(UORACLE−CONTROL), pt:

| pos after batch | ΔAUROC-energy | ΔH-energy | ΔACC |
|---|---|---|---|
| 0 | −2.61 | −1.08 | 0.00 |
| 38 | +1.74 | +1.10 | +0.64 |
| 77 | +5.54 | +3.22 | +1.60 |
| 116 | +4.67 | +3.04 | +1.92 |
| **155 (frozen gate)** | **+2.82** | **+1.68** | +0.96 |

At the frozen final position: `cross_r2` = true, `neg_r2` = false. After the
very first batch the oracle-update probe is briefly worse (bootstrap on a
different set), then consistently and substantially better; gains peak mid-
stream and partially decay but remain above both +1.0 thresholds.

Paired true-class margins (known probe samples): both arms jump +1.45..+1.49
at bootstrap (pos 0), then immediate effects are ~0; UORACLE's accumulated
margin is slightly *lower* than CONTROL (−0.079 at pos 155). The probe AUROC
gain therefore comes from known/unknown score separation, not from pushing
known logits further — consistent with AUROC, not margin, being the channel
through which update-set composition acts.

## Decision (frozen gates, `protocol_frozen_v2.json`)

`cross_R1` AND `cross_R2` AND NOT `neg_R2` → **SUPPORTS_ADAPTATION_HARM**:
under this protocol, replacing DOCO's selection-conditioned update set with
the true shifted-known set produces measurably better prompt updates
(branch-independent probe AUROC-energy +2.82 pt, H-energy +1.68 pt at the
final position; merged AUROC-energy +2.53 pt), at a −1.02 pt ACC cost on the
merged stream (native branch assignment held fixed).

Scope limits: single cell (gaussian_noise sev5), single seed/stream; practical
decision criterion, not a significance test; the counterfactual uses labels
(unavailable at deployment) — this identifies the harm channel, it is not a
method. No sweeps, no further runs, per frozen budget.

## Artifacts

- `smoke_results.json`, `runs/_smoke/{NATIVE,CONTROL,UORACLE}/`
- `runs/UORACLE_gaussian/`, `runs/CONTROL_replay_gaussian/`
  (cache.npz, meta.jsonl, mask_trace.npz, update_trace.npz, probe.npz, state.json)
- `causal_update_results.csv`, `probe_results.csv`, `margins.csv`,
  `analysis_raw.json`
- `execution_manifest.json`, `research_decision.md`
