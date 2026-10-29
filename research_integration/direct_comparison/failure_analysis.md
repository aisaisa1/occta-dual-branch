# Numerical failure analysis — direct DOCO-data comparison

## Evidence boundary

New executed evidence: `ananc_main/execution.json`,
`ofcl_main/execution.json`, their saved predictions, and
`comparison_table.csv`. Gaussian noise severity 5 only; same 407 shifted-old,
512 remaining-U, and (where supported) 100 NINCO novel examples. Clean-known
evaluation contains 100 samples. All fitting uses clean support images,
never S/U evaluation labels. Native backbones are retained.

## DOCO

- Native 1000-way predictions correctly classify **249/407 = 61.18%** of
  the panel's shifted-known examples. The restricted 100-way readout correctly
  classifies **336/407 = 82.56%**. This difference is output-universe
  restriction, not new learning, and the restricted number must not be
  advertised as the original 1000-way benchmark accuracy.
- Native 1000-way energy/negative-entropy AUROC is **0.7222/0.7515** on
  these S/U samples. At the common U-cal budget, native negative entropy
  accepts **113/407 = 27.76%** of S and falsely accepts **24/512 = 4.69%** of U.
- The same-output-universe negative-entropy readout accepts **229/407 =
  56.27%** of S, with **18/512 = 3.52%** U false acceptance. Even this stronger
  restricted readout rejects 43.73% of shifted-known examples.
- No native NINCO output rows or supervised class-addition procedure were
  executed for DOCO. Novel assimilation and forgetting are **N/A**, not
  prototype-adapter results masquerading as native DOCO.

## AnaNC: actual DINO + analytic update/predict/score

- Clean-known accuracy **88/100 = 88%**, but shifted-known accuracy only
  **117/407 = 28.75%** before U→K. This is a substantial clean-to-corrupt
  degradation with the original DINO representation and fixed 5-shot setup.
- Before acquisition: AUROC **0.6576**; **121/407 = 29.73%** S accepted;
  **31/512 = 6.05%** U falsely accepted despite U-cal FA **49/998 = 4.91%**.
  The empirical calibration budget does not ensure an evaluation or
  population budget.
- After the original incremental update: novel accuracy **31/100 = 31%**;
  shifted-old accuracy **102/407 = 25.06%**, a **3.69-point** decrease; clean
  accuracy remains 88%. The second update changes the analytic targets via
  the native ETF projection, so old decision boundaries need not be frozen.
- Novel acceptance is **26/100**, but only **15/100** are correct and
  accepted: admitted-novel purity **15/26 = 57.69%**. Acceptance cannot be
  substituted for verified assimilation accuracy.
- Remaining-U rejection improves to **494/512 = 96.48%**, while shifted-old
  acceptance falls to **91/407 = 22.36%**.
- Runtime is small (24.07 s including feature extraction); failure here is
  prediction/separation quality under corruption, not execution feasibility.
- This does not evaluate unlabeled native test-time learning: AnaNC's update
  requires labels. It also does not evaluate optional APER backbone fitting.

## OFCL: actual native learner and native MOB

### Classification and retention

| Readout | Clean old, before → after | Shifted old, before → after | Novel, before → after |
|---|---|---|---|
| Native trained head | 93% → 92% | 132/407 (32.43%) → 104/407 (25.55%) | 0% → **35%** |
| Native nearest-anchor classifier used by MOB | 96% → 96% | 105/407 (25.80%) → 103/407 (25.31%) | 0% → **17%** |

Head forgetting is **1.00 point clean / 6.88 points shifted**. MOB-classifier
forgetting is **0.00 / 0.49 points**. Old head rows and backbone were verified
unchanged through assimilation: new class competition can reduce accuracy
even without old-weight updates. No stronger causal attribution is required.

### Unknown rejection versus useful acceptance

Native MOB rejects **511/512 = 99.80%** of remaining U both before and after
assimilation, but accepts only **19/407 = 4.67%** of shifted-known examples.
Its high unknown-rejection number is therefore not overall superiority.

After verified assimilation, native MOB accepts **9/100** novel examples,
all nine correct; **91/100 are rejected**. The 100% admitted-novel purity has
denominator nine and is not a robust population guarantee. Novel accuracy
from the trained head is 35%, distinct from MOB accuracy 17% and correct-
and-accepted rate 9%.

The fixed, shared U-calibration procedure on the unchanged MOB margin gives:

| State | Shifted acceptance | U-eval FA | Novel acceptance | Novel correct-and-accepted | Novel purity |
|---|---:|---:|---:|---:|---:|
| Before | 15.97% | 5.47% | 7% (as old classes) | 0% | 0% |
| After | 16.71% | 5.08% | 18% | 12% | 66.67% |

Calibration increases acceptance but is not the native radius operating point.
S/U AUROC remains only **0.5356 before / 0.5522 after**. No score or threshold
was selected using evaluation outcomes.

### Repository mechanism limitations preserved in this execution

- `prompt.py:159–160` does not concatenate the selected prompts into the
  transformer input. The delivered prompt machinery executes but does not
  inject prompt tokens as its name might suggest.
- `engine_open.py:74–87` constructs distance loss through Python scalar math
  and returns a fresh tensor. It does not preserve a differentiable gradient
  from that term to the representation. This is the source as delivered,
  not an external reimplementation or fix.
- The head is fixed-width; this experiment preallocates 110 classes. It does
  not demonstrate arbitrary unbounded dynamic head expansion.
- Only 5 base epochs and 20 incremental epochs were run. These results are
  not claims about a fully converged 200-epoch OFCL protocol.

## What can and cannot be ranked

DOCO has the highest observed shifted accuracy, S/U AUROC, and common-definition
H-score in this shared test, with the masking and supervision qualifications
in `final_comparison.md`. OFCL has higher raw native unknown rejection but
rejects almost all shifted-known examples. AnaNC has higher S/U AUROC than
OFCL's MOB; OFCL's head has higher pre-assimilation shifted accuracy than
AnaNC (32.43% versus 28.75%). These are different readouts, explicitly named.

OFCL head novel accuracy 35% versus AnaNC 31% is a four-example difference on
100 samples; no statistically established superiority is asserted. Native
OFCL MOB novel accuracy is lower, 17%. One seed/corruption, few-shot base
training, differing pretrained representations, and differing adaptation
histories preclude general benchmark-level or algorithm-only superiority claims.

## Precise unsupported outcomes

- Full native equal-supervision TTA comparison: unsupported because AnaNC
  and OFCL require labeled fitting/acquisition while native DOCO adapts
  without stream labels; their pretrained models and training histories differ.
- Verified Places365 U→K: blocked by the flat image dump lacking verified
  class identities. We use the already verified DOCO NINCO asset instead.
- Autonomous class discovery: untested; labels are supplied to assimilation.
- All-corruption rankings, clean DOCO panel accuracy, native DOCO NINCO
  assimilation, and a converged OFCL run: **N/A** in this experiment.

M0–M3 exploratory reliability models and earlier OFCL-style radius adapters
were not used as native-method evidence. No new mechanism was designed.
