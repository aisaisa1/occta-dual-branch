# DOCO-USAC V1 — Accepted-Branch Validation and First Frozen Gaussian Evaluation

Date: 2026-10-19. Cell: gaussian_noise severity 5, seed 1, 5000+5000, batch 64,
156 batches (9984 samples), RTX 3060 12 GB. Control: certified M0 cache
`gateD_stream_cache.npz` (plus the certified bitwise-equal CONTROL replay for the
M0 prompt trajectory). All frozen thresholds used exactly as preregistered in
`implementation_and_ablation_plan.md` §6. No threshold tuning, no new objective,
no extra corruption/seed, no label access in the controller, no certified-baseline
modification. Originals SHA256-verified unchanged after all runs.

---

## FINAL DECISION: **NO-GO**

**Safety gate (gate 2) failed on gaussian, the first applicable gate after smoke.**
M2 is harmful relative to M0 on this cell by a margin beyond the frozen noise
bands on both safety metrics. Per the frozen stop rule the evaluation halts here:
no Brightness cell, no M1/M3, no ablations were launched. The novelty hypothesis
fails its preregistered failure condition 1 (safety) and is reported as failed,
without relabeling.

| Gate (frozen order) | Threshold | Measured | Outcome |
|---|---|---|---|
| 1. Smoke | pre-registered smoke PASS | PASS (6/6 CPU, 3-batch GPU, forced-native M0 bitwise) | PASS |
| 2. Safety (gaussian) | ΔACC ≥ −1.5 pt **and** ΔAUROC-energy ≥ −0.5 pt | **ΔACC = −2.1234 pt, ΔAUROC-energy = −2.0585 pt** | **FAIL → stop** |
| 3. Efficacy (gaussian) | ΔAUROC-energy ≥ +1.0 **or** ΔH-energy ≥ +0.5 | ΔAUROC-energy = −2.0585, ΔH-energy = −2.1082 (also fails; moot) | FAIL (moot) |
| 4. Inert controller | departure ≥ 5% of refine batches | departure = 100% (0/155 NATIVE) | PASS (moot) |
| 5. Baseline beating | > M1 and M3 by 0.5 pt | M1/M3 not run (forbidden after gate-2 stop) | not evaluated |

---

## Phase 1 — Accepted-branch validation (isolated harness)

`test_usac_accepted_branches.py` (6/6 PASS on CUDA, ~1.2 s). The harness drives
the **real** `run_usac._controller_forward` execution path on a tiny mock model
(synthetic features, no ImageNet data). NATIVE_STEP / STRICT_STEP / S1 / S2 /
ABSTAIN outcomes are **deliberately forced inside the harness only** (process-local
monkeypatch of the `decide` call; `usac_core.decide` and all production files
untouched). These forced decisions are test scaffolding, **not** real USAC
adaptation behavior. Frozen criteria were separately confirmed to select NATIVE
on the easy mock landscape (recorded as telemetry in each scenario).

| Scenario | Verified |
|---|---|
| NATIVE_STEP accepted | post-prompt == independent fresh `torch.optim.AdamW` first step on N (atol 2e-6); == closed-form `p + lr·d_N`; EMA fed pre-step prompted stats of N (native semantics); optimizer state `step==1`, `exp_avg == (1−β₁)·g`; ID logits under pre-step prompt, OOD under post-step prompt, merge by native mask; alignment checks pass; real_backward=1 |
| STRICT_STEP accepted | same exact-AdamW equality on the strict subset S; g_S ≠ g_N (>1e-4, distinct subsets); real_backward=1 |
| S1 trust region | with ‖lr·d‖ > ρ·‖p‖ the clip binds; ‖post−pre‖ == ρ·‖p‖ exactly; post == pre + step·(limit/‖step‖); guard-installed candidate ⇒ optimizer rebuilt with empty state, real_backward=0; EMA fed post-candidate stats (guard-path semantics) |
| S2 halving → accept | scripted guard stats (1.0 → 1.5 → 0.9): one halving, s2_fired, post == pre + step/2 exactly; guard-installed path |
| S2 double violation → ABSTAIN | scripted (1.0 → 1.5 → 1.2): action ABSTAIN, reason `source_anchor_failed`, prompt bitwise-frozen, EMA not called, both branches under unchanged prompt |
| ABSTAIN + preview non-mutation | ≥5 candidate-preview forwards; live prompt value, parameter object identity, and requires_grad restored after every preview |

Implementation note (recorded, not redesigned): the real-AdamW accepted path
feeds EMA the pre-step stats (native `forward_and_adapt` semantics) while the
guard-installed path feeds post-candidate stats; both semantics are what the
frozen implementation does and each is verified against itself.

**Phase 1 verdict: PASS.** No production criterion, threshold, or decision was
modified.

## Phase 2 — First frozen full-cell test (M2, gaussian sev5, seed 1)

Run: `runs/M2_gaussian/` via `run_usac.py --arm USAC`; 156/156 batches,
run 688.3 s (2.39× M0's 288.0 s), peak 4998.6 MiB (M0: 4467.0 MiB), no OOM.
Integrity: labels/paths exact vs gateD; train_info SHA256
`54d566bb…81506` matches certified; 312/312 in-run alignment checks argmax-equal,
max |logit diff| 5.08e-5 (< 1e-4); controller label access: none.

### Metrics (known-positive, octta_metrics mirror)

| Metric | M0 (gateD) | M2 (USAC) | Δ (pt) |
|---|---:|---:|---:|
| Known ACC | 62.5000 | 60.3766 | **−2.1234** |
| AUROC-energy | 72.6622 | 70.6037 | **−2.0585** |
| AUROC-entropy | 73.9096 | 72.6093 | −1.3003 |
| H-energy | 67.1991 | 65.0909 | −2.1082 |
| H-entropy | 67.7276 | 65.9303 | −1.7973 |

Prediction flips vs M0: 2808/9984 (28.1%). Oracle envelope recovery: 0%
(negative movement; oracle was +2.53 AUROC-energy).

### Controller telemetry (155 refine batches)

- Actions: NATIVE_STEP 0 (0.0%), STRICT_STEP 2 (1.29%), ABSTAIN 153 (98.71%);
  departure rate 1.00.
- Abstain reasons: `transfer_gate_failed` 151, `source_anchor_failed` 2.
- Accepted-step reasons: `disagreement_strict_transfer` 2 (both STRICT, both
  guard-altered: S1 fired on both; S2 double-violation aborted 2 further
  candidates). Guards: S1 fired 4×, S2 fired 2× (all as abstaining rollback);
  no S2-halving accept occurred.
- Directional agreement A: mean 0.302, median 0.305 (< τ_agree 0.5 on most batches).
- Loss-transfer means — **all negative**: Δ_N→N −0.447, Δ_N→S −0.260,
  Δ_N→E −0.798, Δ_S→S −0.206, Δ_S→N −1.136. On this cell DOCO's own
  sign-normalized first step fails to reduce its own loss on every membership
  slice, so the frozen gate correctly found no hypothesis-robust beneficial step
  on essentially every batch.
- Mean set sizes: |S| 12.7, |N| 26.6, |E| 35.7.
- Step counts: virtual_backward 465, real_backward 50 (bootstrap only),
  auxiliary_forwards 2025, loss_forwards 1560.

### Prompt trajectory divergence vs certified M0

- M0 refine step norm mean 61.43; USAC mean 0.07 — after bootstrap the prompt
  was effectively frozen (2 tiny guarded strict steps only).
- Final prompt state (codebase sum-of-squares convention): M0 11185.16,
  USAC 3014.14; true Frobenius norms 105.76 vs 54.90; relative distance
  0.876, cosine 0.484. Post-prompt L2 max divergence 8171.0.
- Native-mask divergence vs gateD is a downstream consequence of the prompt
  divergence (routing rule itself unchanged).

### Harm mechanism (observation from existing telemetry; no new diagnostics)

M2's near-total abstention reduces adaptation to the 50-step bootstrap. On this
cell M0's continuous native refinement is net beneficial relative to a
bootstrap-only stream, so freezing the prompt loses −2.12 ACC / −2.06
AUROC-energy. The single-batch loss-transfer statistic was negative on essentially
every batch — a first-order, single-batch quantity that, per the design's own
caveat (`mathematical_objective.md` §8), is not a multi-step or population
certificate; the frozen gate nonetheless treats it as an execution gate, and the
safety contract correctly classified the resulting behavior as harmful.

---

## Deliverables

- `test_usac_accepted_branches.py` — Phase 1 harness (6 scenarios, PASS).
- `analyze_usac.py`, `usac_gaussian_results.csv`,
  `usac_gaussian_analysis_raw.json`, `usac_gaussian_gates.json` — metrics,
  telemetry, trajectory, gate evaluation.
- `runs/M2_gaussian/` — cache/mask/usac traces, final prompt, state.json.
- Originals SHA256-verified unchanged; git status shows only the new
  `research_integration/proposed_doco_v1/` directory.

## What was NOT run (per stop rule)

Brightness cell, M1, M3, and ablations A1–A3. No further diagnostic campaigns.
Any redesign of USAC is out of scope for this evaluation.
