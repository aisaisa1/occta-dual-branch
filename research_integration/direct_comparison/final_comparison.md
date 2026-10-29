# DOCO × AnaNC × OFCL — direct comparison on DOCO datasets

## Direct answers

1. **Can AnaNC operate on the DOCO benchmark assets? Yes.** Its original
   DINO backbone and unmodified analytic `update`, `predict`, and `score`
   ran on ImageNet/NINCO/Places365 images. It needs labeled fitting examples;
   it is not a drop-in unlabeled DOCO test-time-adaptation method.
2. **Can OFCL operate on these assets? Yes, with a documented task/data
   adapter.** Its actual native training, head, anchor/radius updates and
   open classifier ran on a 100-old/10-novel panel, using its original ViT.
   This is not an OFCL-style radius substitute on DOCO features.
3. **Does AnaNC outperform DOCO? Not on shifted-known accuracy, S/U AUROC,
   or the matched-definition H-score in this small shared test.**
4. **Does OFCL outperform DOCO? Not on those joint classification/detection
   metrics.** Native OFCL rejects more unknowns, but also rejects 95.33% of
   shifted-known examples. Rejection alone is not overall superiority.
5. **Can OFCL learn verified novel classes on DOCO datasets? Yes in this
   reduced-budget development test:** NINCO head accuracy rises **0% → 35%**
   after supplying five labeled supports per class. Native MOB novel
   accuracy rises **0% → 17%**, with **9% correct-and-accepted**. No autonomous
   discovery claim is made.

## What was actually executed

Gaussian noise severity 5, existing stream seed 1. Shared evaluation:
**407 shifted-known ImageNet-C**, **512 remaining-unknown Places365-C**, plus
**100 verified NINCO-C novel examples** for methods with class addition.
Clean-known comparison uses 100 disjoint ImageNet K-cal images. Source fitting
uses 500 clean old supports; acquisition supplies 50 clean novel supports.
U-cal contains 998 separate examples and never enters classifier fitting.

Successful small shared smoke tests preceded the main panel. AnaNC keeps its
native DINO and original analytic learner (D=5000, reg=100; optional APER off).
OFCL keeps its native ViT/NPZ weights and native preprocessing, training loop,
prompt-forward implementation and MOB. Its new base task uses 5 epochs; its
verified-label incremental task uses a fixed 20 epochs. The classifier head
is preallocated for 110 classes, with only acquired classes active.

DOCO predictions are replayed from the previously verified Gaussian stream,
not regenerated. No full benchmark, new method, or held-out validation ran.
`protocol.md` records precise label maps, sample selection and adaptations.

## A. Shared-test comparison before acquisition

### Matched 100-class output universe

**Important:** DOCO here uses an explicitly restricted 100-class readout of
its cached 1000-way logits. This makes the requested output universe match;
it does not make pretraining, supervision, or adaptation history identical.

All percentages are on the same sample identities. AUROC is a fraction.
`H(acc,AUROC)` uses the DOCO repository definition, not open-set harmonic accuracy.

| System/readout | Clean accuracy | Shifted accuracy | S/U AUROC | H(acc,AUROC) | Shifted acceptance | U-eval FA |
|---|---:|---:|---:|---:|---:|---:|
| DOCO restricted-100, energy | N/A | **82.56%** | 0.8371 | 83.13% | 54.30% | 3.52% |
| DOCO restricted-100, negative entropy | N/A | **82.56%** | **0.8514** | **83.83%** | **56.27%** | 3.52% |
| AnaNC, native DINO + analytic classifier | 88.00% | 28.75% | 0.6576 | 40.01% | 29.73% | 6.05% |
| OFCL trained head (closed-set only) | 93.00% | 32.43% | N/A | N/A | N/A | N/A |
| OFCL native MOB | 96.00% | 25.80% | 0.5356 | 34.82% | 4.67% | **0.20%** |
| OFCL original MOB score, shared U-cal threshold | 96.00% | 25.80% | 0.5356 | 34.82% | 15.97% | 5.47% |

Except native MOB, operating thresholds use the same predeclared procedure:
strict high-score order statistic accepting at most 49/998 U-cal examples
(4.9098%). Evaluation false acceptance can differ. OFCL's native MOB uses
its actual radius decision, whose U-cal FA is 3/998 (0.3006%). Its lower U
FA is not a matched operating point.

Under the shared calibration procedure, negative-entropy DOCO restricted-100
has `H_open` **70.49%**, AnaNC **33.51%**, and OFCL **23.27%**. This separate
metric is the harmonic mean of shifted correct-and-accepted rate and U
rejection. It must not be confused with DOCO's H(acc,AUROC).

### Native 1000-way DOCO, same S/U sample subset — context only

| Score | Shifted accuracy | S/U AUROC | H(acc,AUROC) | Shifted acceptance | U-eval FA |
|---|---:|---:|---:|---:|---:|
| Energy | 61.18% | 0.7222 | 66.24% | 24.08% | 5.08% |
| Negative entropy | 61.18% | 0.7515 | 67.45% | 27.76% | 4.69% |

This retains DOCO's native class universe; AnaNC/OFCL in this experiment
have only 100 old classes. Therefore it is **not** a class-universe-matched
native ranking. Both views are provided rather than hiding the restriction.

The existing full Gaussian official DOCO result is **62.50% accuracy**,
**0.7391 entropy AUROC / 0.7266 energy AUROC**, on its original full stream.
Those numbers come from
`reports/phase2_doco_reproduction/table1/ratio_50/doco/places365/official_output/doco_261016_225543_ICPL_ID5k-OOD5k_L8.txt`
and are context, not numerically pooled with the smaller shared panel.

## B. Verified-label U→K: separate task-specific comparison

At T0 the novel labels are not in the active output universe; at T1 all 110
classes compete. Novel accuracy is therefore zero before acquisition. The
models are evaluated on the same held-out 100 novel examples in both states.

| System/readout | Novel accuracy before → after | Clean old before → after | Shifted old before → after | Clean / shifted forgetting |
|---|---|---|---|---|
| AnaNC native | 0% → **31%** | 88% → 88% | 28.75% → 25.06% | 0.00 / 3.69 pp |
| OFCL trained head | 0% → **35%** | 93% → 92% | 32.43% → 25.55% | 1.00 / 6.88 pp |
| OFCL native MOB classifier | 0% → **17%** | 96% → 96% | 25.80% → 25.31% | 0.00 / 0.49 pp |
| DOCO native U→K | N/A | N/A | N/A | N/A |

Forgetting is signed before-minus-after accuracy on fixed old examples.
OFCL old head rows and backbone remained bitwise unchanged through T1;
retention degradation can occur through competition with newly trained rows.

### Open-set outcomes after acquisition

| Method/rule | Novel acceptance | Novel correct-and-accepted | Admitted-novel purity | Shifted acceptance | Remaining-U rejection |
|---|---:|---:|---:|---:|---:|
| AnaNC, U-cal threshold | 26% | 15% | 57.69% (15/26) | 22.36% | 96.48% |
| OFCL native MOB | 9% | 9% | 100% (9/9) | 4.67% | 99.80% |
| OFCL MOB score, U-cal threshold | 18% | 12% | 66.67% (12/18) | 16.71% | 94.92% |

OFCL learns verified new classes, but useful open-set recognition remains
weak. The head's 35% classification accuracy cannot be substituted for the
MOB decision's 9% correct-and-accepted rate. AnaNC's 31% versus OFCL head's
35% is a four-example difference; statistical superiority is not established.

## C. Runtime and memory

| Executed scope | Wall time | Main components | Peak allocated GPU | Peak host working set |
|---|---:|---|---:|---:|
| AnaNC small panel, including both updates/evaluations | **24.07 s** | DINO extraction 20.83 s; base/incremental analytic fits 0.218/0.107 s | 576.30 MiB | 1263.14 MiB |
| OFCL small panel, including both states | **137.50 s** | T0 training 54.11 s; T1 training 18.66 s; two inference passes 30.69/30.54 s | 1014.66 MiB | 1577.30 MiB |
| DOCO cached metric replay | about 0.19–0.23 s per readout | CPU score/metric computation only | N/A | N/A |
| Prior instrumented DOCO full Gaussian cell, context only | 288.02 s stream + 9.63 s build | 9,984 delivered images, full adaptation | 4467.04 MiB | N/A |

These timings cover different work and sample counts; no end-to-end speedup
factor against DOCO is claimed. OFCL head/MOB rows share the same execution,
so their repeated timing fields must not be summed. GPU memory is allocated
tensor memory; host memory is process peak working set, not the GPU total.

## D. Observed failures and comparison limits

- **DOCO:** substantial shifted-known rejection at the calibrated point;
  native 1000-way class competition; no tested native verified-NINCO U→K.
- **AnaNC:** large clean-to-corrupt accuracy drop, some shifted-old degradation
  after its native incremental update, and low admitted-novel purity.
- **OFCL:** head learning transfers incompletely from clean few-shot supports
  to severe corruption; native MOB is extremely restrictive; new-head
  competition reduces old performance despite unchanged old weights.
  Delivered prompt/dis_loss implementation limitations are documented in
  `failure_analysis.md` and were preserved, not repaired.

Invalid claims include:

1. A full native equal-supervision DOCO/AnaNC/OFCL benchmark ranking. DOCO
   has supervised ImageNet pretraining and cached unlabeled TTA; AnaNC uses
   DINO plus labeled supports; OFCL has a newly fitted small supervised base
   task. Different preprocessing and representations are retained.
2. Calling the restricted DOCO readout native 1000-way accuracy, or treating
   its masking improvement as a new adaptation result.
3. Using earlier Gate D's `known_acc_s` as AnaNC classification accuracy:
   that field used DOCO predictions. This run calls `AnaNC.predict` itself.
4. Using earlier miniImageNet OFCL assimilation or DOCO-feature radius adapters
   as native OFCL-on-DOCO results. This run executes actual OFCL training.
5. Claiming autonomous discovery: NINCO labels were verified and supplied.
   Places365 class acquisition remains blocked by absent class identities.
6. Treating this one-cell, one-seed, 100-novel-example reduced-budget test as
   all-corruption performance, a converged OFCL benchmark, or population-risk
   control. U-cal and U-eval false acceptance are separately reported.

## Artifacts and reproducibility

Requested deliverables: `protocol.md`, `ananc_results.csv`,
`ofcl_results.csv`, `comparison_table.csv`, `failure_analysis.md`, and this
report. Additional execution support: `panel.json`, native per-run JSON and
prediction NPZs, successful smoke artifacts, and external scripts.

Run in the verified environment for each repository:

```text
python -B prepare_panel.py
python -B run_native.py --method ananc --smoke --run-tag _retry
python -B run_native.py --method ofcl --smoke --run-tag _retry
python -B compare.py --smoke
python -B run_native.py --method ananc
python -B run_native.py --method ofcl
python -B compare.py
```

Existing output paths are protected against overwrite; reproduction should
use a fresh isolated output directory or explicitly new artifact paths.
Source hashes and panel hashes are saved in execution JSON. No original
DOCO/AnaNC/OFCL source or previous result was edited. The comparison ends
here; no proposed admission method or additional benchmark was launched.
