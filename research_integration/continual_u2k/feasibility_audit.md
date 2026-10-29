# Continual U→K Feasibility Audit (DOCO, 1000-class)

Date: 2026-10-18. Evidence basis: repository inspection only (no new GPU runs).
All claims cite actual code or on-disk artifacts.

## Verdict

**CONDITIONALLY FEASIBLE.** No hard blocker exists for a controlled A/B/C
development comparison in the full 1000-class ImageNet setting with verified
NINCO acquisition, live DOCO online adaptation, and two post-acquisition
domain states. Conditions are listed in `integration_contract.md` §8 and are
all resolvable by freezing rules before execution (no scientific blocker).

## 1. DOCO code inspection (exact references)

All paths relative to `DOCO/imagenet/`.

### Evaluation entry point and stream construction

- `octta_main.py:43-87`, `evaluate`: loads the base classifier via
  `robustbench.utils.load_model(cfg.MODEL.ARCH, cfg.CKPT_DIR,
  cfg.CORRUPTION.DATASET, ThreatModel.corruptions)` (46-51), builds the
  adaptation wrapper (53), then loops `severity × corruption_type`
  (60-61). `reset_model_if_needed` (29-40) resets only when
  `corruption_index == 0`; for every later corruption it logs "not
  resetting model" — i.e., **adaptation state persists across corruptions
  within a severity block** (continual online adaptation).
- Stream: `octta_data._load_with_ood` (157-220). ID = `CustomImageFolder`
  over `DATA_DIR/ImageNet-C/<corruption>/<severity>` subset to
  `CORRUPTION.NUM_EX` in folder order (168-169). OOD =
  `OODImageFolder` (flat, label −1; 242-269) or `RecursiveImageFolderOOD`
  (folder, label −1; 274-310), subset by
  `np.random.RandomState(cfg.RNG_SEED)` over glob/sorted order
  (`_subset_ood_dataset` 139-154). `ConcatDataset([id, ood])` (219).
  Loader: batch 64 (launcher), `shuffle=True, drop_last=True`, generator
  seeded with `cfg.RNG_SEED`, `worker_init_fn=seed_worker`
  (`_build_loader` 313-325). Official ratio-50 cell = 5000 ID + 5000 OOD
  (`imgnetcXratio_octta.sh`: `NUM_ID_SAMPLES=5000`, OOD count derived from
  50% ratio; `cfgs/ood_doco.yaml`).
- Metrics: `octta_metrics.get_metrics` (134-220) calls `model(imgs)` once
  per batch under `torch.no_grad()` (adaptation happens inside `forward`,
  enabled by `@torch.enable_grad()` on `forward_and_adapt`,
  `method/doco.py:380`), collects logits/scores, computes acc, AUROC,
  FPR@95, OSCR, AUOSCR, H-score after the stream.

### Backbone, classifier, feature tensors

- `Standard_VITB` = `timm.create_model("vit_base_patch16_224",
  pretrained=True)` (`robustbench/model_zoo/imagenet.py:45-46,94-95`).
  Timm 1.0.3 resolves the HF tag `vit_base_patch16_224.augreg2_in21k_ft_in1k`;
  cached under `reproduction_setup/.runtime/hf-cache` (verified directory
  `models--timm--vit_base_patch16_224.augreg2_in21k_ft_in1k`). 1000-way
  head `vit.head = nn.Linear(768, 1000)`; `_C.num_classes = 1000`
  (`conf.py:174`).
- `PromptViT` (`method/vpt.py:10-100`) wraps the ViT:
  - `forward_features` (53-66): prompted tokens `[B, T+P, 768]`, P=8
    (`conf.py:162`), CLS at index 0.
  - `forward_raw_features` (88-100): unprompted tokens; output is after
    `vit.norm`, so `[:, 0]` is exactly the **head-input feature space**
    (`forward_head` consumes it; `doco.py:304`, `vpt.py:68-71`).
  - `prompts` is the only trainable parameter
    (`doco.configure_model` 354-362; `collect_params` 365-367;
    `octta_methods.setup_doco` 140-161).

### Domain compensation and persistent state

- `doco.DOCO` (`method/doco.py:17-335`): state =
  `adapted_prompt_stats = (batch_mean, batch_std, prompt)` (198-202),
  EMA-updated (65-73); routing loads the saved prompt into the live model
  before prompted forward (79-81). Bootstrap on the first ID batch does
  `warmup_step = cfg.OPTIM.STEPS = 50` inner updates (170-203;
  `ood_doco.yaml:33`); later ID batches do `refine_step = 1` (31, 139-168).
  Source statistics `train_info = (std, mean)` of 300 entropy-filtered
  clean ImageNet-train CLS features (`obtain_src_stat` 283-323;
  `SRC_NUM_SAMPLES=300`, `conf.py:177`).
- **Adaptation loss is classifier-free**: `forward_and_adapt` (380-404)
  loss = L2 batch-stat alignment to `train_info` + β·Frobenius structural
  preservation of the pairwise cosine matrix; the frozen head only
  produces the returned logits (398). The classifier never enters the
  gradient path.

### ID/OOD scoring and sample selection

- Routing score: `_compute_routing_features` (75-92) — max cosine
  similarity of (raw or prompted) CLS to **`model.vit.head.weight`
  rows** `[C, D]`; `ood_scores = (1 − max_cos)·100` (112).
- Selection: `_predict_id_mask` (94-106) — append scores to a deque of
  maxlen `DOCO_GMM_POOL_SIZE=512`, fit `KMeans(n_clusters=2,
  random_state=0, n_init=10)` on the pooled history, label the
  **lower-score cluster as ID**. `min_samples_for_adapt = 1` (36); ID
  batches with `>1` sample are adapted (248).

### How current-batch decisions affect subsequent batches

`x_id` composition (108-124) determines which samples drive the prompt
update (139-203); the updated prompt changes (a) the next batch's routing
features (79-81), hence its scores, hence its KMeans input and ID/OOD
split, and (b) the next batch's classification logits (`forward` on
prompted features). The score pool accumulates across batches and across
corruptions (deque is only cleared by `reset()`, 327-335, which
`octta_main` calls only at `corruption_index == 0`). This is a genuine
causal loop: any change to the routing prototype set (condition C) can
change selection now and model state later.

Note (inherited behavior, must be documented, not fixed): in the refine
path the returned ID logits are computed with the batch-entry prompt
(output precedes `optimizer.step()`, 398-401); in the 50-step bootstrap
path they come from the last inner step on the same batch. No
cross-batch or cross-domain future leakage exists in either path.

## 2. Existing research artifacts to reuse (no reruns)

- Frozen native baseline: `reports/phase2_doco_reproduction/table1/ratio_50/
  doco/places365/official_output/doco_261016_225543_ICPL_ID5k-OOD5k_L8.txt`
  — gaussian_noise sev5: **ACC 62.50%, entropy AUROC 73.91%**; full
  15-corruption mean 64.42%.
- Certified instrumentation equivalence (predictions exact, logits
  max-abs-diff 0, state fingerprint identical):
  `research_integration/reports/instrumentation_equivalence.md`. Wrapper
  pattern proven by `code/run_doco_instrumented.py` (sys.path import of
  `imagenet/` without modifying it).
- Measured cost of one full 5000+5000 cell with live adaptation: **288.0 s
  stream + ~10 s build, peak GPU 4467 MiB**
  (`direct_comparison/final_comparison.md:129`).
- Verified NINCO identities and supports:
  `research_integration/manifests/novel_classes.json` — **10 verified
  NINCO classes** ("non-ImageNet-1K categories by construction", verified
  folder identities), 5 clean supports each (50 absolute paths,
  `D:\datasets\DOCO\NINCO\NINCO_OOD_classes\<class>\...`), test rule =
  "all corrupted images of the class except the corrupted twins of
  support files (matched by filename)", per-class test counts summing to
  **885** (gaussian_noise sev5; the same 885 identities exist under every
  corruption — verified identity overlap 1.0 in P2,
  `reports/p2_replication.md:34-41`).
- Frozen cal/eval split convention: `manifests/su_partition.json`
  (stream index `% 5 == 0` → calibration pool; U-cal order-statistic
  threshold at strict cal FA ≤ 5%). K pool:
  `manifests/k_pool.csv` (5000 labeled clean ImageNet-train rows).
- Direct-comparison baseline behavior (restricted-100 and native-1000
  DOCO scores, AnaNC/OFCL outcomes):
  `direct_comparison/final_comparison.md`, `protocol.md`.
- Research-chain decisions that frame this experiment: admission failure
  is not representation-limited (`reports/gap_falsification.md` Q4:
  no threshold meets R1/R2; best novel-vs-U AUROC 0.71–0.75) and Gate F
  proposed a reliability-gated method (`reports/gate_f_decision.md`) whose
  simple variant was rejected (`reports/method_decision.md`). The present
  A/B/C experiment is a *control* on adaptation-side class-state
  coordination, not a proposed method.

### Datasets verified on disk (`D:\datasets\DOCO\`)

`ImageNet/train` present; `ImageNet-C`, `PLACES365-C`,
`NINCO_OOD_classes-C` each contain **all 15 corruptions** at severity 5
(directory inventory), so a multi-corruption chronological stream with
≥2 ordered post-acquisition domains needs no new data. `NINCO/
NINCO_OOD_classes` has 64 class folders (10 used as the panel).

## 3. Full-class expansion feasibility

| question | finding | evidence |
|---|---|---|
| NINCO classes disjoint from old classes? | Yes by construction | NINCO = non-ImageNet-1K categories (`novel_classes.json identity_basis`; NINCO dataset design). Old vocabulary = full ImageNet-1000. No WNID overlap possible. |
| Disjoint from remaining-unknown (Places365-C)? | Different source datasets and file identities; semantic overlap is a residual confounder, not a construction overlap | Places365-C flat val dumps (`octta_data.py:62`) vs NINCO class folders; documented as confounder, not blocker |
| Clean 5-shot supports available and test-separated? | Yes | 50 support paths in `novel_classes.json`; test rule excludes filename twins; disjointness asserts passed in prior gates (`gap_falsification.md:18-19`) |
| 1000+N readout with existing backbone? | Yes trivially | Head is `nn.Linear(768, C)`; expansion = replace with `Linear(768, C+N)` whose first 1000 rows are the frozen original weights; N=10 adds 7,680 parameters. Adaptation optimizer holds only `model.prompts` (`doco.py:63`), so new rows are never trained |
| New-class scores comparable without eval-label leakage? | Yes, via a frozen deterministic prototype rule | New rows = support-mean head-input CLS features (`forward_raw_features[:,0]`), rescaled to the mean L2 norm of the original 1000 head rows (norm moment-match; uses supports + frozen head only). No evaluation label enters. Score-scale mismatch remains failure mode 8 to be measured, not assumed fixed |
| Expansion can influence online ID selection? | Yes — in condition C only | Routing prototypes are literally `vit.head.weight` (`doco.py:77`). C computes max-cos against all 1000+N rows; B against rows 0..999 (identical to A). Selection, x_id, prompt updates, and all later states can then diverge — the causal channel required for C |
| B vs C isolates adaptation-side class-state synchronization? | Yes | B and C share the same expanded head matrix, same supports, same stream, same init; the *only* difference is the prototype slice entering `_compute_routing_features`. Because the adaptation loss is classifier-free (§1), any downstream difference is attributable to the routing/selection state change — exactly the coordination hypothesis |
| Comparable old/novel scores without eval labels? | Yes | Predictions from the expanded head; acceptance thresholds from the frozen U-cal order-statistic rule (labels of U-cal used only for threshold selection, as in all prior gates) |

### Conditions (all pre-execution freezes, not blockers)

1. Prototype rule fixed exactly as above (no variants, no tuning).
2. Stream sizes multiples of 64 minus documented drop_last remainder;
   identical sample identities and order across A/B/C via one seeded
   loader construction per domain (proven pattern:
   `run_doco_instrumented.py:108-118`).
3. `HF_HOME`/`TORCH_HOME` set to the repository-local caches (verified
   values in `reproduction_setup/command_evidence.txt:885-886`) so the
   timm checkpoint loads offline.
4. Bootstrap intra-batch effect (50 inner steps on the first ID batch)
   inherited from native DOCO and identical across A/B/C; documented,
   not modified.
5. Evaluation module is ours (labels ≥ 1000 and per-group splits are not
   expressible in `octta_metrics.get_metrics`, which masks with
   `labels < cfg.num_classes`, `octta_metrics.py:170`); official-style
   metrics recomputed separately for comparability.

## 4. Bottom line

- 1000+N readouts are constructible: **yes** (frozen linear extension of
  the existing head in its own feature space).
- Condition C can genuinely change future online adaptation: **yes**,
  through the verified routing→selection→prompt→next-batch loop
  (`doco.py:75-124, 139-203`), with the adaptation loss itself unchanged.
- Implementation can proceed without touching any frozen baseline: all
  additions are import-and-wrap, the pattern already certified equivalent
  for passive instrumentation.
