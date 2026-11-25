# E0 implementation audit (RTX 5080, 2026-11-25)

Spec: `port_5080/PACE_FINAL_SPEC.md` B, together with `port_5080/PART5_5080_PROMPT.md` sections 1–3.

Every fact in the 3060 audit table was re-read on the 5080 from the code in this repo at commit `f09a23b+`. Line numbers
refer to that tree. Measurements come from `e0_audit.py`, which writes `e0_checks.json`.

## E0.1 Position of K2: logit in and out, correction in the reconstructed 768-d CLS feature space
`strong_method/diag/final_tables_k2.py:47-58`, class `K2`:
- **Reconstruct.** `f = (L - b) @ pinv(W).T` (`:52`), with W, b taken from `diag/head_vitb_augreg2_wb.npz` (`:24-25`).
- **Moments.** Computed per chunk of 64 = one batch (`:53-54`). `mu = x.mean(0)`. `sd = x.std(0) + 1e-6`, the population
  std (ddof 0).
- **EMA.** `0.9*old + 0.1*new` on mu and sd, not on the variance (`:55-56`). It is initialised with the first batch's
  moments.
- **Re-colour.** `(x - mu)/sd * SD_SRC + MU_SRC` (`:57`), then back to logits with `@ W.T + b` (`:58`).
- **Order.** The EMA is updated before the current batch is corrected.

Measured properties of the head:
- W is 1000×768 with rank 768 (full column rank) and cond 34.1.
- Reconstruction on fp32 logits is exact: max |err| 8.5e-7.
- Stored harness logits are fp16. The fp16 storage error is max 3.9e-3 per logit, which is 4.7e-4 relative in feature space.
- K2 on fp16 vs fp32 logits (A0 seed 1, places365 domain 0): ACC 61.859 vs 61.879, AUROC 77.865 vs 77.865, argmax agreement
  99.96 %.

The correct term is "calibration of the penultimate CLS feature, implemented post-hoc from the logits" (conflict C1).
It is not logit calibration, and it is not a module inside the network.

K2 feeds back into nothing. It is applied offline to stored logits in `port_5080/tables_part2.py`
(`stream_seed`, `K1 = k1(L1)`), after the harness has finished. Routing, loss, optimizer and prompt never see K2.

## E0.2 Source and target statistics
- **Source.**
  - What it is: DOCO `train_info`, the std/mean of the un-prompted ViT-B/16 CLS over 300 ImageNet-train images.
  - Where it comes from: `imagenet/method/doco.py:311` `obtain_src_stat`. On the 5080 it is replaced by the 3060 tensors,
    `port_5080/source_stats_3060.pt` (hash-checked, prefixes d02947c73d0f / 3a9583545dd8).
  - Why: the torch 2.11 DataLoader permutation differs from the 3060's (`port_5080/linux_paths.py:81-115`, amendment
    A1). The two global RNG draws of the native loader are replayed (`:109-110`), so later RNG use is unchanged.
  - Use: K2 re-colours with the same tensors (`final_tables_k2.py:26-27`).
- **Target.**
  - Moments are taken over all 64 samples of the batch, known and unknown. There is no routing mask in K2.
  - EMA ρ = 0.9 with eps 1e-6 on std. State is carried across all domains of a stream and reset only per stream-seed
    (`tables_part2.py`, one `K2()` per stream_seed).

## E0.3 DINOv2
- **Model.** Official `dinov2_vitl14_lc` (Meta torch hub, linear-4 head with 1000 ImageNet classes), loaded from the local
  hub cache only (`shared_trunk/prompt_dino.py:29-46`; `eval()`, every `requires_grad=False`).
  - `dinov2_vitl14_pretrain.pth` sha256: `d5383ea8f4877b2472eb973e0fd72d557c7da5d3611bd527ceeb1d7162cbf428`
  - `dinov2_vitl14_linear4_head.pth` sha256: `73c5311cbe56f606deb4601363a6b96c7d5411f8b212d8ac562c5b17a92ee94f`
  - The head was made by Meta, not by us.
- **Input.** Resize 256 (bicubic), CenterCrop 224, ImageNet mean/std (`shared_trunk/run_st.py:68-71`, used by
  `port_5080/dino_list_infer.py:34`). TF32 is off (`:60`). Logits are stored as fp16.
- **Adaptation.** None. No target statistic, optimizer or EMA touches DINOv2.
- **Fusion** (`dual_backbone/final_system.py:35-56`):
  - Class score: `(logsm K2(ViT) + logsm DINO)/2` (LOGP).
  - Detection score: `Z(lse K2(ViT)) + Z(lse DINO)` (ZRUN).
  - RunningZ: B = 64, MOM 0.99 (`:32`). The first batch uses its own mean/var + 1e-8. Every other batch is normalised
    with statistics from previous batches only, and the update comes after the normalisation (`:47-56`).
  - Both choices were made on dev (Places365, SSB-Hard) in DB1 (`dual_backbone/PROTOCOL_DB1_DEV.md:22-26, 47-50`).

## E0.4 DOCO (`imagenet/method/doco.py`, `imagenet/cfgs/ood_doco.yaml`)
**Configuration**
- Prompts: 8 tokens (`DOCO_PROMPT_NUM: 8`).
- Optimizer: `AdamW([prompts], lr=self.lr)`, re-created every batch (`:63-64, :171, :207`). lr = `OPTIM.LR` 0.1.
  - Torch defaults: betas (0.9, 0.999), eps 1e-8, wd 0.01. cfg `WD 0.01` equals the torch default.
  - cfg `BETA 0.9` is not passed to AdamW.

**Routing** (`:80-122, :136`)
- CLS: un-prompted for the bootstrap, then the saved prompt once one exists (`:85-88`).
- OOD score: cosine to the head weight rows, `ood = (1 - max cos)*100`.
- A FIFO of 512 feeds `KMeans(2, random_state=0, n_init=10)`. The cluster with the lower centre is ID (`:115-121`).

**Loss** (`:409-433`)
- `||σ - σ_s|| + ||μ - μ_s|| + β ||S_prompt - S_raw||_F`, β = 0.5 (`DOCO_BETA`).
- `loss.backward(); optimizer.step(); optimizer.zero_grad()`.

**Adaptation steps**
- Bootstrap: 50 steps (`warmup_step`, `:215`) on the first batch with more than 1 routed-ID sample
  (`min_samples_for_adapt = 1`, `:36, :276`).
- Refine: 1 step per batch (`refine_step = 1`, `:31, :181`).
- Saved prompt: `(1-α)·old + α·new`, α = 0.999 (`:66-78`).

**Prompt init**
- Seed 1: the VPT init of the P1 `INITIAL_STATE`.
- Seeds 2–3: xavier-uniform redraw with `torch.Generator().manual_seed(seed)` (`strong_method/run_sm8.py:269-281`). Data
  and order are identical across seeds.

**Output parity**
- The A0 harness is bitwise equal to the P1 cache on every batch, plus the boundary state (`run_sm8.py:359-364, 405-412`).

## E0.5 Continual timing and leakage
**Prediction timing** (`doco.py:276-292, 409-433`)
- Routed-ID samples get logits from the forward pass before `optimizer.step` on the same batch. During the bootstrap
  these are the logits of the 50th step's forward.
- Routed-OOD samples are inferred after the update (`_infer_ood`, `:241-247`), under the prompt updated on this batch.
- This is within-batch transduction (standard TTA, no labels). It is reported as is.

**EMA timing**
- K2: the EMA is updated with the current batch, then the batch is corrected.
- RunningZ: the batch is normalised with past statistics, then the statistics are updated.
- Saved prompt: updated after the refine step.

**State carried across domains** (`run_sm8.py:262-306`, `boundary_state.pt`, `po_state.pt`)
- prompts and saved prompt stats, FIFO pool, AdamW state (F, `po_state.pt`), K2 EMA, RunningZ.
- Reset happens only before an independent stream (and seed). Domain boundaries are never used to change adaptation.

**Labels**
- Labels are read only for evaluation (`run_sm8.py:257` `# labels for evaluation only`; metrics after the trajectory).
- No future data is used: K2 and RunningZ are causal (chunks in stream order).

## E0.6 Data and hardware (`dataset_manifest.csv`, `environment.json`)
**Open set** (IN-C sev 5 and LAION-C intensity 3, ratio 0.50)
- 90 IN-C domains (6 streams × 15) and 36 LAION-C domains (6 × 6).
- Every domain: N = 9984 = 4992 known + 4992 unknown, 156 batches, no duplicate sample IDs, 997 known classes present.
- The known set of each domain is identical across the 6 OOD streams (same ID data; only the OOD source differs).

**Closed set**

| Benchmark | Domains | Batches | N per domain |
|---|---|---|---|
| IN-C | 15 | 78 | 4992 |
| IN-A, IN-R, IN-Sketch | 1 each | 79 | 5000 |
| IN-L | 6 | 78 | 4992 |

**Decodability.** Every listed image was decoded when the P1 caches were built (Part 1–3 manifests COMPLETE). Every
harness run re-checks the hashes (`port_5080/run_sm_linux.py:60-84`).

**Environment**

| Item | Version |
|---|---|
| Python | 3.10.22 |
| torch | 2.11.0+cu128 |
| cuDNN | 91900 |
| numpy | 1.22.4 |
| sklearn | 1.0.1 |
| scipy | 1.7.3 |
| timm | 1.0.9 |
| GPU | RTX 5080 16303 MiB, driver 620.70.06 |

**Peak VRAM** (reserved, P1 harness A0/PO_LR, Parts 1–3): ≤ 5.96 GiB. The E0 smoke is the E3 Gate 1 run
(`parity_report.json`).

## E0.7 Metrics (`e0_checks.json` → `metric_tests`: all PASS)
- **ACC:** on known samples only.
- **AUROC:** `roc_auc_score(known, score)`, where a higher score means known. Energy = lse(logits). Ties count 0.5,
  equal to Mann–Whitney.
- **H:** `2·ACC·AUROC/(ACC+AUROC)`, computed per domain first, then averaged. The synthetic test shows that pooled
  averaging gives a different result.

## E0.8 Sample size and the spec's nominal values
- **Nominal vs actual N.** The spec says 5000 + 5000. The native drop_last gives 156 × 64 = 9984 (4992 + 4992). The
  native value is kept.
- **LAION-C domains.** The spec says 15 domains; LAION-C has 6 (C3).
- **Prompts per method.** 1 for PACE, 2 for TRIADE (C8: PO_LR for the class, PO_LR_ALL for the score).

## Conflicts C1–C8 (from PART5 section 2; status after the 5080 re-check)
- **C1, K2 term:** confirmed (E0.1). The name used is "CLS-feature calibration reconstructed from logits".
  - E6A uses the 768-d reconstructed space under that name.
- **C2, pre-registration:** confirmed.
  - IN-C is the development benchmark.
  - LAION-C and closed-set IN-A/R/Sketch/L are the first out-of-sample evaluations.
  - E3–E12 hypotheses are confirmatory only through `frozen_config.yaml`, which is committed before their runs.
- **C3:** LAION-C has 6 domains (E0.6).
- **C4, E5 ratios > 0.5:** these follow the "non-native" rule locked in `frozen_config.yaml`. The OOD-source counts are
  audited before E5.
- **C5:** E3 replaces Part 4. Amendment A2-2 was committed before any A2 run (`7f691b8`). The harness is
  `strong_method/run_lrf.py`, with read-only E3 logging.
- **C6:** dev = Places365 IN-C seed 1. Confirmatory IN-C tests use the 5 other streams.
- **C7:** unit = benchmark × stream × seed, with a cluster bootstrap and Holm (`frozen_config.yaml`).
- **C8:** TRIADE costs 2 ViT runs in E8.

## Reuse map (verified)
**REUSABLE** (stored logits + masks, `COMPLETE.json` complete, P1 manifests COMPLETE, hash-checked by every harness run)
- IN-C, 6 streams × seeds 1–3: A0 (seed 1 = P1 cache), PO_LR, PO_LR_ALL, DINOv2-L lc.
- LAION-C, 6 × seeds 1–3: the same arms.
- Closed set: IN-C (Part 1) and IN-A/R/Sketch/L (Part 3).

**Missing**
- Open-set Source-only (M0) logits do not exist. M0 needs a GPU inference-only pass (90 IN-C + 36 LAION domains), added
  to tier 1.

**CPU parity gate before reuse:** E1/E2 must reproduce `TABLES_PART2_5080.json` with max |diff| = 0.0000 (stage 2,
`parity_report.json`).

## Provenance of the E3 harness (`strong_method/run_lrf.py`)
Two versions of `run_lrf.py` were used for runs. They differ in a single line.

| Version | sha256 | Used by |
|---|---|---|
| Old (`7f691b8`) | `6f8fd1f3b98027e1bbb7087b2604ea0922355c6ce8515d59960131a5e871444f` | First Gate 1 run (RS10, 16:34–16:47) |
| Final (`c0198f9`) | `3b06c35f4596e79d8917370930cb5e30ea03335915b943eccbc9bd8724a27afa` | Gate 2 (PS65), the Gate 1 re-run and the whole dev grid |

**The diff.** The one changed line is in `E3Log.flush`, which writes `e3_steps.csv`:
- old: `csv.DictWriter(f, fieldnames=self.FIELDS, restval="")`
- final: `csv.DictWriter(f, fieldnames=self.FIELDS, restval="", lineterminator="\n")`

This changes only the line endings of the diagnostic CSV (CRLF → LF). It does not touch the trajectory, the outputs or
the gates.

**The first Gate 1 run** (old hash) passed: 156 batches bitwise equal to the P1 cache, boundary equal, 205 E3 rows. It
was moved to `runs/_gate_lrf/main_places365_RS10_20261125164705` and kept.

**Gate 1 re-run.** At the user's request (2026-11-25), Gate 1 is re-run with the final hash, so that Gates 1 and 2 and
the dev grid record the same `run_lrf.py`.
- Script: `port_5080/lrf_gate1_rerun.sh`.
- Result: `port_5080/logs/lrf_gate1_rerun.json`, which records `run_lrf_sha256`.
- The re-run directory is also moved to `runs/_gate_lrf/`.
- To make room for it, the dev chain was stopped right after Gate 2 PASS. If an RS20 domain run had already started, it
  was moved to `runs/_blocked_rw`.
