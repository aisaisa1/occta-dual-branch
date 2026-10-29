# Implementation and Ablation Plan — DOCO-USAC (M2)

Design-only contract. **No implementation and no GPU runs in this task.** All
future code lives under `research_integration/proposed_doco_v1/`; `imagenet/`
originals and all certified baselines/caches remain untouched and read-only.

## 1. Future file layout

```
research_integration/proposed_doco_v1/
  problem_formulation.md              # this design set (5 docs)
  algorithm_design.md
  mathematical_objective.md
  sota_overlap_matrix.md
  implementation_and_ablation_plan.md
  protocol_frozen.json                # to be written BEFORE any run (§5–6 frozen here)
  run_usac.py                         # runner (extends causal_update_diagnostic patterns)
  run_smoke_usac.py                   # smoke (§4)
  analyze_usac.py                     # metrics + gates (octta_metrics mirror)
  runs/{M1,M2,M3,A1,A2,A3}_{gaussian,brightness}/   # future outputs
```

Runner reuses, verbatim where possible: instance-level patch of `DOCO.forward`
(separated `native_mask`/`update_mask` contract), `build_instrumented_loader`,
probe machinery, `state.json`/`cache.npz`/`mask_trace.npz`/`update_trace.npz`
schemas, in-run single-sample alignment assertions — all proven in
`doco_component_audit/` (smoke PASS, bitwise CONTROL≡gateD, train_info sha
chain). M0 results come from **existing certified caches** (gateD gaussian,
p2 brightness); no M0 rerun.

## 2. Method arms (frozen)

| Arm | Definition | Novelty status |
|---|---|---|
| **M0** | native DOCO; certified caches gateD (gaussian) / p2 (brightness) | certified baseline |
| **M1** | confidence-weighted DOCO: weights `w_i = sigmoid((τ − s_i)/t)` on the `L_stat` mean/std of native set `N`, `t = IQR(s_N)+1e-6`; one step on `N`; no controller, no guards (`mathematical_objective.md` §7) | standard reweighting; no novelty claim |
| **M2** | DOCO + USAC controller: hypotheses `{S,N,E}`, transfer gate `Δ`, actions NATIVE/STRICT/ABSTAIN, guards S1+S2 (`algorithm_design.md` §3) | candidate method |
| **M3** | gradient-surgery baseline: PCGrad projection of `g_N` against `g_S`,`g_E`, sign-normalized step on `N` every batch, S1 only, no abstain (`mathematical_objective.md` §7) | standard technique; no novelty claim |

Controller telemetry (every refine batch, saved to `update_trace.npz`):
`|S|,|N|,|E|, A, Δ_{N→N}, Δ_{N→S}, Δ_{N→E}, Δ_{S→S}, Δ_{S→N}, action,
reason_code, S1_fired, S2_fired`. Departure rate = fraction of refine batches
with action ≠ NATIVE_STEP. Required for inert-controller gate (§6).

## 3. Implementation requirements (binding)

1. Controller operates **only** on refine batches (`t ≥ 1`); bootstrap is the
   unmodified `_bootstrap_new_prompt` (50 native steps).
2. Inference routing bitwise-native: ID logits = `x[N]` under pre-step prompt;
   OOD = `x[~N]` under post-step prompt (unchanged on abstain); merge by `N`.
3. Virtual steps are closed-form AdamW first steps (no optimizer object);
   smoke must verify ≈ `optimizer.step()` to 1e−5 relative on 3 batches.
4. `Δ` evaluations use load/restore prompt; live-prompt non-mutation asserted.
5. NaN/Inf in any gradient/loss/`Δ` ⇒ ABSTAIN (reason `nonfinite`).
6. Frozen constants exactly: `τ_agree=0.5, ε=0, ρ=0.1, β_E=0.25, min_H=2`,
   one S2 halving. No tuning after first M2 run; any change voids the freeze.
7. Originals SHA256-verified before/after (reuse `protocol_frozen_v2.json`
   hash map); `train_info` sha logged and compared across arms.

## 4. Smoke (pre-registered, must PASS before any full run)

3 batches × {M1, M2-forced-NATIVE, M2-full, M3} on gaussian:

- **inert-control equivalence:** M2 with controller forced to NATIVE_STEP
  reproduces M0 bitwise (logits max|diff| 0.0, mask/paths/labels exact,
  final prompt fingerprint equal) — the extended version of the certified
  CONTROL≡gateD smoke;
- set construction: `S ⊆ N ⊆ E` every batch; `N` bitwise = native KMeans mask;
- alignment checks ≤1e−4, argmax equal; probe/non-mutation analog for `Δ`
  forwards; `train_info` sha equal across arms; originals hash OK;
- NaN-guard path exercised synthetically (inject NaN loss ⇒ ABSTAIN logged).

FAIL ⇒ STOP, no full runs.

## 5. Frozen preliminary evaluation

- **Cells:** gaussian_noise sev5 (primary; causal effect established there) and
  brightness sev5 (generalization; no oracle envelope — safety + report only).
- **Protocol:** identical certified protocol — seed 1, 5000+5000, batch 64,
  9984 samples/156 batches, `ood_doco.yaml` hyperparameters unchanged.
- **Metrics (frozen):** merged-stream acc, AUROC-energy, AUROC-entropy,
  H-energy, H-entropy (`octta_metrics.py:134-228` mirror, known-positive).
  Primary comparison metric: **AUROC-energy** (oracle effect +2.53 pt there);
  secondary: H-energy, ACC (safety).
- **Reference envelope (oracle, gaussian):** ΔAUROC-energy +2.53, ΔH-energy
  +0.45, ΔACC −1.02 (UORACLE vs gateD). A label-free controller is expected
  to recover a *fraction* of this; success bars below are set accordingly.
- **Noise band:** 0.5 pt (as in the causal diagnostic).
- **Run budget:** smoke + M1×2 + M2×2 + M3×2 = 7 full runs; +3 ablations
  (gaussian only) **only if** M2 passes safety and efficacy (§6): total ≤ 10.
  Est. wall time ≤ 2× native (~12 min/run) ⇒ ≤ ~2.5 h.

## 6. Frozen decision gates (evaluated in order; stop at first failure)

1. **Smoke gate:** §4 PASS, else STOP (no method claim).
2. **Safety gate (both cells):** M2 vs M0: ΔACC ≥ −1.5 pt **and**
   ΔAUROC-energy ≥ −0.5 pt on each cell. Violation ⇒ "M2 harmful", STOP,
   report telemetry; no ablations.
3. **Efficacy gate (gaussian):** M2 vs M0: ΔAUROC-energy ≥ **+1.0 pt** (≈40%
   of oracle gap) **or** ΔH-energy ≥ +0.5 pt, **and** ΔAUROC-energy ≥ +0.5 pt
   on brightness (directional confirmation). Failure ⇒ null result, STOP
   (report M1/M3 comparisons; no ablations).
4. **Inert-controller gate:** departure rate ≥ 5% of refine batches on
   gaussian. Violation ⇒ metric movement not attributable to the controller;
   report as "inert", no novelty claim.
5. **Baseline-beating gate:** M2 must exceed **both** M1 and M3 by > 0.5 pt
   (noise band) on gaussian AUROC-energy. Violation ⇒ "no added value over
   standard techniques" (explicit overlap verdict per
   `sota_overlap_matrix.md` §5.4), STOP.

All gates frozen here, before any run; single stream/seed; practical decision
criteria, not significance tests.

## 7. Ablations (gaussian only; only after gates 2–3 PASS; budget +3 runs)

| ID | Toggle | Question answered |
|---|---|---|
| A1 | no STRICT fallback (disagreement ⇒ ABSTAIN instead) | is the conservative action needed, or is abstain enough? |
| A2 | no transfer gate (act on `A ≥ τ_agree` alone) | does equating agreement with benefit hurt? (must be ≤ M2; if A2 ≈ M2, the transfer gate is unnecessary complexity — report honestly) |
| A3 | no guards (S1/S2 removed) | do the safeguards matter for safety? |

Ablations are diagnostic; they do not rescue a failed gate and are not
cherry-picked into the headline claim.

## 8. Cost accounting (implementation target)

- Per refine batch vs M0: +2 backward (shared grad-forward on `x_E`),
  ≤5 no-grad subset forwards (≤64 samples each), 1 guard forward on `E`;
  bootstrap unchanged; routing/OOD/merge unchanged.
- Estimated ≤2× M0 wall time full stream; memory +2 prompt-sized grad buffers
  (negligible; 8×768 floats each); optimizer state: fresh AdamW per batch as
  in M0 (no extra state); abstain batches skip the optimizer entirely.
- M1 cost ≈ M0 (one weighted reduction). M3 cost ≈ M0 + 1 backward.

## 9. Deliverables on execution (future task, separate approval)

`protocol_frozen.json` (byte-equal copy of §2/4/5/6 constants), smoke
results, per-arm runs + telemetry, `analyze_usac.py` outputs (results CSV,
gates JSON), a USAC report with the gate outcomes, and an updated research
decision — mirroring the causal-diagnostic reporting pattern. This task stops
here: method design and implementation contract delivered; no code written,
no runs executed.
