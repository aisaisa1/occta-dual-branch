# E4-D1 Report: Class-Relational ID/OOD Separability Diagnostic

**Verdict: NO-GO** (pre-registered gate: validity 4/4 PASS, coverage 0/3 FAIL,
numeric 5/7 FAIL).

Date: 2026-10-27. CPU only (`cuda_used: false`), no model loaded, no GPU, no
closed-loop run, no native/baseline/S3 artifact modified. New artifacts only
under `research_integration/semantic_e4d1/`. This document is the STOP point
for E4-D1.

Note on the requested location: there is no `doco-imporved` directory (or
branch/doc reference) anywhere in this repository - searched before starting.
The deliverable path given in the instruction (`research_integration/semantic_e4d1/`)
is therefore used, and this diagnostic is written as input to the improved-DOCO
direction.

---

## 1. Objective and relation to C2 / PR3

C2 (`clustering_c2/C2_REPORT.md`) returned **NO-GO** with exact native parity
(126/126 domains, 126/126 pool hashes) and only **+0.57 pp oracle threshold
headroom** on the native max-cosine score: threshold placement is exhausted, so
the constraint is the *ranking* (S3 routing AUROC 0.6915). E4-D1 therefore tests
**ranking-side score families** computed from matched **PRE-UPDATE routed
features** (`routed_cls`, routing-time, per batch: raw on batch 0, prompted
afterwards) against the **frozen 1000-class head weights**, respecting each
batch's native prompt state (`routing_feature_source` verified per batch).

Score families were fixed a priori in `run_e4d1.py` (all oriented higher =
more OOD):

| score | definition | role |
|---|---|---|
| `max_cosine` | `(1 - cos1) * 100` | native reference, parity-gated |
| `margin_top1_top2` | `(cos2 - cos1) * 100` | top1-top2 margin |
| `conc_top3` | `(mean_1000 - top3_mean) * 100` | top-k similarity concentration |
| `conc_top5` | `(mean_1000 - top5_mean) * 100` | top-k similarity concentration |
| `class_relative_z` | `(mean_1000 - cos1) / std_1000` | class-relative, **pre-registered primary** |

Policy (enforced in code and recorded in `summary.json`):
- `no_post_update_logits`: only `routed_cls` + `head_weight` are read;
  `pre_raw_logits` / `pre_routed_logits` / token arrays / cache logits are
  deliberately never loaded (no mixing of post-update logits).
- `no_test_label_tuning`: labels are used only for evaluation metrics and
  evaluation-time matched operating points (the FPR@TPR device); no score is
  ever fit, selected, or calibrated on labels.
- `no_learned_fusion`: this deliverable is **descriptive ranking diagnostics
  only**; no fusion exists here, and any future fusion must be separately
  pre-registered with held-out tuning (Section 9).

## 2. Commands and environment

```powershell
$env:PYTHONDONTWRITEBYTECODE='1'
$py = 'reproduction_setup\.runtime\mamba\envs\doco\python.exe'

# Step 1 - capture coverage audit (run first)
& $py -B -m research_integration.semantic_e4d1.run_e4d1 --phase audit
# Step 2 - labeled limited pilot (3-batch capture, contract-complete dir)
& $py -B -m research_integration.semantic_e4d1.run_e4d1 --phase pilot
```

Environment: Python 3.9.23, numpy 1.22.4, torch 2.0.1+cu117 (CUDA unused),
scikit-learn 1.0.1. Pilot elapsed 4.0 s.

## 3. Coverage audit (performed first; no full-S3 claim)

`results/e4d1_001/coverage_audit.json` - 6 capture directories scanned under
`scoring_ablation/results/`:

| capture dir | batches | samples | missing required contract fields | pilot-eligible |
|---|---|---|---|---|
| preupdate_smoke_001 | 3 | 192 | batch_number, stream/domain scalars, routing_feature_source, FIFO sha256 | no |
| preupdate_smoke_002 | 3 | 192 | batch_number, FIFO sha256, routing_feature_source | no |
| preupdate_smoke_004 | 3 | 192 | batch_number, FIFO sha256, routing_feature_source | no |
| preupdate_smoke_005 | 3 | 192 | FIFO sha256, routing_feature_source | no |
| preupdate_smoke_006 | 3 | 192 | FIFO sha256 | no |
| preupdate_smoke_007 | 3 | 192 | (none) | **yes** |

- **All six dirs are duplicate re-runs of the same 3 batches**: union of
  `sample_indices` across every capture = **192** (identical IDs and path order
  in every dir). Unique coverage = **1 stream, 1 domain, 192 samples**.
- Coverage vs S3 scope (12 streams / 126 domains): **frac_streams 0.083,
  frac_domains 0.008, samples 192 vs 1,257,984 cached**.
  `full_s3_feature_coverage_claimed: false` - explicitly not claimed.
- Cross-run determinism control: smoke_006 vs smoke_007 `routed_cls`,
  `max_cos`, `id_mask` **identical** on all 3 batches (the two most complete
  captures). smoke_001 predates the contract (extra non-contract
  `prompted_tokens` on batch 0, its `routed_cls` differs from 007) - excluded.
- Conclusion recorded by the audit: only a **labeled limited pilot** is
  possible; a GO verdict additionally requires the pre-registered coverage gate.

## 4. Validation (`results/e4d1_001/validation.json`)

| check | result |
|---|---|
| score reconstruction parity, `max_cos` | **1.19e-07** max abs diff (gate <= 1e-05) |
| score reconstruction parity, `ood_score` | **1.53e-05** max abs diff (gate <= 1e-04) |
| reconstruction method | `F.cosine_similarity(routed_cls, head_weight, dim=2)` float32, mirroring `doco.py:86-91` + `ood=(1-cos)*100` at `doco.py:112` |
| native mask replay from reconstructed score (FIFO, K=2, random_state=0, n_init=10) | **exact** on all 3 batches |
| FIFO digest chain (sha256 over float32 bytes) | batch0-before = empty-string sha, chain batch0-after = batch1-before = ... **all valid** |
| prompt lineage | batch0 `raw` and `routed == raw_routing_cls`; batches 1-2 `prompted` and `routed != raw` - **consistent** |
| head frozen | `head_weight` bit-identical across all batches |
| sample IDs | 192/192 unique indices, 192/192 unique paths, no duplicates |
| known label mapping (independent) | path wnid -> `imagenet_class_index.tensorflow.json` -> index vs captured label: **0 mismatches / 98** |
| unknown identity | **94/94** unknown paths under `PLACES365-C` |
| S3 cross-reference (informational) | pilot native AUROC 0.774 vs S3 full-domain `routing_auroc` 0.725 for `imagenet_c_gaussian_noise_places365_sev5` (n=9,984); pilot 95% CI [0.704, 0.839] contains 0.725 |

Native operating anchors on the pilot (from captured `id_mask`, n=192,
98 known / 94 unknown): **FR_S 0.3163, FA_U 0.2553, admission 0.4740**.

## 5. Pilot results - ranking (per domain; benchmark level identical, n_domains=1)

AUROC / standardized pAUC@FPR<=0.10 with stratified paired bootstrap
(2,000 draws, seed 0), from `per_domain_metrics.csv` + `bootstrap.csv`:

| score | AUROC [95% CI] | ΔAUROC vs native [95% CI] | P(Δ>0) | pAUC@0.10 (Δ) |
|---|---|---|---|---|
| max_cosine (native) | 0.7738 [0.7035, 0.8393] | - | - | 0.5491 |
| **class_relative_z (primary)** | **0.7840 [0.7160, 0.8499]** | **+0.0099 [-0.0081, +0.0282]** | 0.869 | 0.5402 (**-0.0089**) |
| margin_top1_top2 | 0.6891 [0.6109, 0.7635] | -0.0845 [-0.1407, -0.0334] | 0.001 | 0.5326 (-0.0165) |
| conc_top3 | 0.7127 [0.6369, 0.7842] | -0.0612 [-0.1128, -0.0108] | 0.007 | 0.5558 (+0.0067) |
| conc_top5 | 0.6276 [0.5447, 0.7063] | -0.1455 [-0.2191, -0.0721] | 0.000 | 0.5237 (-0.0254) |

- The margin and concentration families are **clearly worse** than max cosine
  (all Δ CIs exclude 0 on the negative side).
- The primary class-relative score is **slightly better in point AUROC
  (+0.010) but not resolvable** (CI includes 0) and its CI **upper bound
  (+0.028) sits below the +0.03 gate** on this domain. pAUC@0.10 is slightly
  worse (-0.009): the primary loses in the low-false-admission tail while
  gaining in the mid-FA region used by the native operating point.

## 6. Pilot results - matched operating points and recovery

Evaluation-time thresholds on each score (never deployed): matched-FA_U holds
unknown leakage at the native mask's FA_U 0.2553; matched-FR_S holds FR at the
native 0.3163. Recovery is measured against the native mask (`operating_points.csv`,
`recovery.csv`):

| score | FR_S @ matched FA_U | FA_U @ matched FR_S | recovered known / new unknown @FA | precision | recall |
|---|---|---|---|---|---|
| native mask (anchor) | 0.3163 | 0.2553 | - | - | - |
| max_cosine threshold | 0.3265 | 0.2553 | 0 / 0 | - | - |
| margin_top1_top2 | 0.4490 | 0.4681 | 3 / 6 | 0.333 | 0.097 |
| conc_top3 | 0.4592 | 0.3830 | 7 / 5 | 0.583 | 0.226 |
| conc_top5 | 0.6327 | 0.4681 | 7 / 8 | 0.467 | 0.226 |
| **class_relative_z** | **0.2857** | **0.2128** | **4 / 2** | **0.667** | **0.129** |

At the native operating point the primary recovers 4 of the native's 31
false-rejected knowns (12.9%) while admitting only 2 new unknowns (precision
0.667), and it lowers FA_U to 0.213 at matched FR_S - the two operating-point
directional gates PASS. These are small numbers on n=192 and are reported as
pilot signal only.

Descriptive statistics (labels used; no fitting - `score_stats.csv`,
`score_correlations.csv`):

- Cohen's d (unknown vs known): class_relative_z **1.149**, max_cosine 1.073,
  conc_top3 0.748, margin 0.732, conc_top5 0.407.
- Redundancy: class_relative_z vs max_cosine Pearson 0.967 / Spearman 0.975
  (the class-relative z is a near-monotone transform of max cosine plus a
  per-sample background term); conc_top5 vs native only 0.536 (most distinct,
  and worst AUROC).

## 7. Pre-registered gate (`summary.json`, constants fixed before running)

| group | check | required | measured | result |
|---|---|---|---|---|
| validity | max_cos parity | <= 1e-05 | 1.19e-07 | PASS |
| validity | ood parity | <= 1e-04 | 1.53e-05 | PASS |
| validity | mask replay parity | exact | exact | PASS |
| validity | sample-ID label mismatches | 0 | 0 | PASS |
| coverage | streams | >= 12 | **1** | **FAIL** |
| coverage | domains | >= 60 | **1** | **FAIL** |
| coverage | samples | >= 38,400 | **192** | **FAIL** |
| numeric | ΔAUROC (primary vs native) | >= +0.030 | **+0.0102** | **FAIL** |
| numeric | ΔpAUC@0.10 | >= +0.020 | **-0.0089** | **FAIL** |
| numeric | FR_S reduction @ matched FA_U | >= +0.030 | +0.0408 | PASS |
| numeric | FA_U increase @ matched FR_S | <= +0.010 | -0.0426 | PASS |
| numeric | recovery precision @ matched FA_U | >= 0.50 | 0.667 | PASS |
| numeric | recovery recall @ matched FA_U | >= 0.05 | 0.129 | PASS |
| numeric | domains with ΔAUROC > 0 | >= 0.50 | 1.00 (n=1) | PASS |

**Verdict: NO-GO** - validity is clean, but the coverage gate fails by design
of the available capture, and the numeric group fails on the two ranking gates
(AUROC, pAUC) that E4-D1 exists to test.

## 8. Coverage limitation and smallest additional capture

**Limitation (must be stated with every number above):** all available feature
capture is 3 batches / 192 samples of ONE domain of ONE stream. Every metric in
Sections 5-6 is a single-domain pilot estimate (bootstrap CIs are correspondingly
wide); per-benchmark aggregation covers `n_domains = 1`. Nothing here claims S3-wide
feature coverage, and the pilot cannot satisfy the coverage gate.

**Smallest additional capture that would satisfy the pre-registered gate**
(proposal only - not executed; requires a GPU baseline capture run, not a new
experiment, and is explicitly out of scope for this task):

- **597 new capture batches**: extend the pilot domain from 3 to 10 batches
  (+7), and capture the first 10 batches of the other 5 domains
  (59 domains x 10) spread over all 12 streams = **60 domains, 600 batches,
  38,400 samples** - exactly meeting streams >= 12, domains >= 60,
  samples >= 38,400.
- Rationale: bootstrap SE of ΔAUROC(primary vs native) is 0.0090 at n=192;
  scaling as 1/sqrt(n) gives ~0.0050 at 640 samples/domain, so a true +0.03
  effect would resolve at ~6 sigma per domain and much tighter in benchmark
  macros (30 domains/benchmark); pAUC@0.10 tail resolution improves from
  1/94 to 1/320 unknowns.
- Mechanics: passive capture wrapper only (PR3 contract, as in smoke_007),
  native routing/adaptation authoritative, one model call per batch, no score
  affecting the live route. Captured batches: 600; stream executions: 12
  (through domain index 4 each). This is a baseline capture, not a closed-loop
  or adaptation experiment.
- Gates cannot be lowered post-hoc to chase a GO: any smaller capture plan
  would be a new study with its own a-priori pre-registration.

## 9. Descriptive diagnostics vs learned fusion

E4-D1 contains **descriptive ranking diagnostics only**: score distributions,
Cohen's d, rank/pearson correlations, AUROC/pAUC, and evaluation-time matched
operating points. There is no learned component anywhere - no fusion weights,
no calibration, no threshold deployed, no selection on labels. The primary
candidate was pre-registered, not picked from the five scores. If a learned
fusion of score families is ever attempted, it must be a separate,
pre-registered study with held-out (non-test) tuning data; the redundancy
measurement here (class_relative_z ~0.97 Spearman with native) is exactly the
kind of evidence such a study must plan around.

## 10. Interpretation

1. **Harness validity is closed**: reconstruction parity at float32 ulp level,
   exact native mask replay from the reconstructed score, FIFO digest chain,
   prompt-state lineage, frozen head, and independent sample-ID/label
   validation all pass - the NO-GO is about the signal, not the harness.
2. **Only the class-relative family shows positive signal, and it is weak**:
   ΔAUROC +0.010 (P(>0)=0.869, CI [-0.008, +0.028], CI upper < gate), with
   clearly better behavior at the native operating point (FR -0.041 at matched
   FA_U; recovery 4/2 at precision 0.667) but a slightly worse low-FA pAUC.
3. **Margin and top-k concentration are ruled out on this pilot**: all three
   are significantly worse than max cosine (ΔAUROC -0.06 to -0.15, CIs
   exclude 0), despite some of them producing attractive recovery counts at
   matched points (recovery alone is not ranking improvement).
4. **Coverage dominates the verdict**: even a positive numeric result could
   not produce GO at 1/126 domains. The honest conclusion is "promising but
   unproven primary; two families falsified; capture coverage is the binding
   next step".

## 11. Limitations

- n=192 (98 known / 94 unknown), one domain (`gaussian_noise__sev5`,
  stream `imagenet_c__places365__sev5`); pAUC tail resolution 1/94.
- Matched-FA_U / matched-FR_S thresholds are evaluation-time counterfactuals
  computed from labels; they are not deployable thresholds and never enter
  routing. KMeans-as-decision-layer was not re-evaluated here (covered by
  C1/C2); E4-D1 isolates ranking only.
- Pilot native AUROC (0.774) is +0.049 above the S3 full-domain value (0.725):
  consistent within the pilot CI, but it confirms the pilot is a noisy,
  somewhat easier sample of that domain.
- The duplicate capture directories cannot be pooled as independent data
  (identical sample IDs) - pooling would be pseudo-replication; only
  smoke_007 was used.
- No post-update/cache logits were read at any point; `pre_routed_logits`
  present in the capture were ignored by design (they belong to PR3's readout
  diagnostics).

## 12. Artifacts (all under `research_integration/semantic_e4d1/`)

- `run_e4d1.py` - phases `audit | pilot`.
- `results/e4d1_001/coverage_audit.json` - capture inventory, duplicate
  analysis, determinism control, coverage fractions.
- `results/e4d1_001/validation.json` - parity, FIFO chain, lineage, sample IDs,
  S3 cross-reference.
- `results/e4d1_001/per_domain_metrics.csv` (5 scores x 1 domain),
  `benchmark_metrics.csv` (same, tagged `level=benchmark, n_domains=1`),
  `bootstrap.csv` (AUROC/delta CIs), `operating_points.csv` (native anchor +
  2 matched points per score), `recovery.csv`, `score_stats.csv`,
  `score_correlations.csv`, `per_sample_scores.npz` (192 samples x 5 scores +
  labels/indices/native mask for audit).
- `results/e4d1_001/summary.json` - gate constants, 14 gate checks, verdict.
- This report: `E4D1_REPORT.md`.

## 13. STOP

E4-D1 ends here: no GPU, no closed-loop adaptation, no baseline or native
modification (`git diff -- imagenet` empty; only new files under
`research_integration/semantic_e4d1/`), no fusion, no test-label tuning. Next
action requires a new instruction - most naturally, authorizing the ~597-batch
additional capture of Section 8 (with the same pre-registered gate) or a
separately pre-registered fusion study.
