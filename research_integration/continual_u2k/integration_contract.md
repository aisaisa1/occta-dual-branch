# Integration Contract — Continual U→K A/B/C on DOCO

This contract freezes how the extension is integrated around unmodified
DOCO. It is binding for any implementation under
`research_integration/continual_u2k/`. Original DOCO, AnaNC, OFCL and
OFCL–VLM sources and all previous results remain untouched.

## 1. Baseline definition

- System under test: DOCO as delivered — `Standard_VITB`
  (`vit_base_patch16_224`, HF cache
  `reproduction_setup/.runtime/hf-cache`), `cfgs/ood_doco.yaml`
  hyperparameters (prompt 8, EMA 0.999, β 0.5, pool 512, AdamW lr 0.1
  wd 0.01, STEPS 50), `SRC_NUM_SAMPLES=300`, `RNG_SEED=1`,
  `TEST.BATCH_SIZE=64`.
- The 1000-class ImageNet vocabulary is never replaced or reduced. Any
  statement of old-class performance refers to the full 1000-way head.

## 2. Code insertion points (wrap only, no original edits)

All new code lives under `research_integration/continual_u2k/` and
imports DOCO via `sys.path` exactly as the certified wrapper does
(`research_integration/code/run_doco_instrumented.py:36-51`).

| component | wraps | mechanism |
|---|---|---|
| `stream.py` | `octta_data._resolve_eval_layout`, `_build_eval_transform`, `_subset_ood_dataset`, `CustomImageFolder`, `OODImageFolder` | Rebuilds the per-domain `ConcatDataset` in identical order (same subsets, same seeded DataLoader), optionally appending a novel-test component; returns sample paths/labels via a `_WithPaths`-style dataset (proven pattern, `run_doco_instrumented.py:70-118`) |
| `expanded_doco.py` | `doco.DOCO` (subclass), `method/vpt.PromptViT` | At the acquisition event: snapshot the original head weight `W0 = vit.head.weight.detach().clone()` `[1000,768]`; replace `vit.head` with `nn.Linear(768, 1010)` whose rows 0..999 are `W0` and rows 1000..1009 are the frozen novel prototypes (§4). Override `_compute_routing_features` (`doco.py:75-92`) to take a prototype slice parameter: **B → `W0`; C → full `head.weight`**. Override `forward` only to extend the returned logits (already produced by the expanded head) — no other behavioral change. `train_info`, EMA state, KMeans pool, losses untouched. |
| `runner.py` | `octta_main.evaluate` loop, `get_metrics` | Loads model via `robustbench.utils.load_model` + `octta_methods.build_adaptation_model` (identical to `run_doco_plain.py:56-61`), runs the frozen chronological stream, performs the acquisition event between domains for B/C, records per-sample outputs and provenance |
| `evaluate.py` | — (new) | Extension metrics on saved predictions; official-style metrics (acc, AUROC, H-score, per `octta_metrics` definitions) recomputed separately over the same predictions for the old-class/remaining-U groups |

The passive-instrumentation pattern (monkey-patched recording forward,
original numerics untouched) was certified prediction-exact and
state-identical in `reports/instrumentation_equivalence.md`; the same
discipline applies here.

## 3. Conditions A / B / C (frozen definitions)

All three share: identical checkpoint, `obtain_src_stat` inputs, RNG
seed, per-domain sample identities and arrival order, batch size, and no
state reset between domains (native continual behavior,
`octta_main.py:29-40`). Each condition keeps one persistent DOCO state
across the entire chronological stream.

**A — Native reference.** Unmodified DOCO (1000-way head, routing over
the 1000 head weights). Consumes the same 3-domain stream as B/C,
including the novel-test images (they are simply unknown samples for A).
The acquisition event is recorded as a no-op. Acquired-class metrics are
N/A (never a substituted number).

**B — Classifier-only expansion.** At the acquisition event (fixed
stream position, §2 of `abc_protocol_draft.md`), the head is expanded to
1010 rows by the frozen prototype rule. Routing/ID selection continues
to use `W0` (the original 1000 prototypes) — DOCO's adaptation-side ID
selection and update logic are byte-for-byte the original for the
original class state. Acquired classes are recognized by the expanded
final classifier only; they are **not** trusted as adaptation ID (they
can still be routed ID by the native score rule if their max-cosine to
the 1000 old prototypes falls in the low cluster — that is the frozen
native rule erring, not B granting trust). No hyperparameter or logic
change anywhere else.

**C — Class-state synchronization.** Identical to B in every respect
(same expanded head matrix, same prototypes, same supports, same
initialization, same stream) **except** that routing uses all 1010
prototype rows. Acquired classes are thereby eligible for DOCO's own
deterministic ID selection (max-cosine score → pooled KMeans(2) →
lower-score cluster = ID). If selected, they enter
`_compute_raw_id_alignment_loss` / `forward_and_adapt` like any other ID
sample, changing the prompt update and therefore subsequent model
states. Remaining unknowns are excluded by the same frozen rule unless
that rule itself misroutes them. No test label is used anywhere in
selection; no gating network, no new trainable module, no search.

### B vs C causal isolation (verified implementable)

- Adaptation loss is classifier-free (`doco.py:380-396`), so the only
  channel from class state to adaptation is routing → selection →
  `x_id` → prompt → later batches. B freezes that channel at the
  original 1000-state; C opens it to 1010. Any B-vs-C difference in
  predictions after the acquisition boundary is attributable to
  adaptation-side class-state synchronization, not to the readout
  (identical) or supervision (identical).
- Implementation tracing requirement: log, per batch, `id_mask`, the
  routing prototype count, score-pool digest, and prompt-state digest;
  assert (i) B and C heads are bitwise identical at the acquisition
  boundary, (ii) B's pre-acquisition trajectory is bitwise identical to
  A's, (iii) the first B/C divergence, if any, occurs in routing scores
  after acquisition and propagates to a later batch's prompt digest.

## 4. Frozen novel-class registration rule

- Features: head-input CLS = `PromptViT.forward_raw_features(x)[:,0]`
  (post-`vit.norm`, the space `vit.head` acts on).
- For each acquired class c: `μ_c` = mean of its 5 clean support
  features; `w_c = μ_c · (mean_{k<1000} ‖W0_k‖₂ / ‖μ_c‖₂)`.
  The norm moment-match uses only support features and the frozen head;
  it is deterministic and evaluation-label-free.
- Rows 1000..1009 are frozen buffers thereafter; the optimizer still
  holds only `model.prompts` (`doco.py:63`).

## 5. Supervision and information contract

| event | legal information |
|---|---|
| Stream adaptation (any condition) | Unlabeled images only (native DOCO) |
| Acquisition (B/C) | The 50 support paths + labels from `manifests/novel_classes.json`, once, at the fixed event position |
| Acceptance thresholds (evaluation only) | U-cal pool labels per domain (Places365-C, index%5==0), strict order statistic, cal FA ≤ 5% (frozen rule from `su_partition.json`) |
| Prohibited everywhere | Evaluation labels (stream S/U/novel-test labels) in any fitting, selection, threshold, or rule choice; retrospective composition analysis is computed post-hoc and never feeds back |

## 6. What is *not* claimed

- NINCO acquisition is **not** part of the official DOCO benchmark;
  this is a documented extension with its own metrics. Official-style
  metrics (1000-way acc, S/U AUROC, H-score as defined in
  `octta_metrics.py`) are reported separately for the old/remaining-U
  groups.
- A is a native reference, not a U→K competitor; its acquired-class
  cells are N/A.
- No OFCL prototype is transferred into DOCO feature space; the OFCL–VLM
  project is untouched. No AnaNC rerun; no full DOCO benchmark rerun.

## 7. Artifact and hashing contract

- Unique run directory per execution
  (`results/run_<timestamp>_<tag>/`); nothing overwritten.
- SHA-256 recorded for: `imagenet/method/doco.py`, `method/vpt.py`,
  `octta_main.py`, `octta_data.py`, `octta_metrics.py`, `octta_methods.py`,
  `conf.py`, `cfgs/ood_doco.yaml`, `manifests/novel_classes.json`,
  `manifests/su_partition.json`, the support image files, and every new
  file under `continual_u2k/`, at run start; re-verified at run end.

## 8. Conditions carried from `feasibility_audit.md`

1. Prototype rule as in §4 — frozen, no variants.
2. Stream order/identities shared across A/B/C (single builder, seeded).
3. Repo-local `HF_HOME`/`TORCH_HOME` for offline checkpoint load.
4. Bootstrap intra-batch effect inherited identically from native DOCO.
5. Extension evaluation in `evaluate.py`; official-style metrics kept
   separate.

All five are pre-execution freezes achievable without scientific risk.
