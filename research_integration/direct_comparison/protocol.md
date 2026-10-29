# Direct comparison — locked small development protocol

## Scope and compatibility decision

Evaluate actual AnaNC and OFCL functions on original DOCO dataset images.
No M0–M3 gates or exploratory classifier fits are evidence for these methods.
No full DOCO benchmark is rerun. All new artifacts live in this directory.

Native environments verified:
- AnaNC: `C:/Users/s2/cl try/ANANC/AnaNC/scripts/python.exe`, torch
  2.6.0+cu126, timm 1.0.15; original DINO ViT-B/16, local cached weights.
- OFCL: `C:/Users/s2/cl try/OFCL/.venv_ofcl/Scripts/python.exe`, torch
  2.1.2+cu121, timm 0.6.7; original OFCL ViT-B/16 implementation and local
  `OFCL/ViT-B_16.npz` weights.
- DOCO: certified Gaussian stream and logits already captured in Gate D.

AnaNC's analytic `update`, `score`, and **its own `predict`** execute unchanged.
No NCM substitution and no DOCO-feature substitution. Optional AnaNC backbone
first-session adaptation is disabled; no backbone is retrained. AnaNC requires
labeled clean source supports and cannot natively update from unlabeled DOCO
stream examples. This is its native learner/representation on an adapted data
protocol, not a native unlabeled-TTA comparison.

OFCL executes original `engine_open.train_one_epoch`, native model forward,
anchor/radius updates and `open_classfier`. Its miniImageNet checkpoint is not
an ImageNet-100 checkpoint and will not be relabeled as one. A new small T0
state is learned from the frozen old supports using its original pretrained
backbone. This changes the dataset/task schedule and training budget, not the
backbone or algorithm. All source code stays immutable.

## Frozen samples and class universe

- Gaussian noise severity 5, original stream seed 1 only.
- 100 old ImageNet classes from the existing `old_classes.json` manifest:
  all 500 clean supports (5/class). Global ImageNet IDs map explicitly to
  local 0–99; no other ImageNet class is a positive fitting example.
- 10 verified NINCO classes from existing `novel_classes.json`: 50 clean
  supports (5/class), mapped to local 100–109. No new class identities.
- S: all 407 stream-eval examples belonging to those old classes.
- U-cal: all 998 Places365-C calibration examples, used only to set a
  threshold, never classifier fitting.
- U-eval: first 512 remaining-unknown eval examples in the frozen stream
  order. This choice is fixed before scoring.
- Novel evaluation: first 10 filename-ordered held-out examples per existing
  novel class, 100 total, excluding all support filename twins.
- Clean-known evaluation: one existing K-cal image per old class, 100 total;
  disjointness from old supports is asserted before execution.
- No M2 held-out corruption/class set is accessed.

All methods receive identical evaluation image identities. AnaNC/OFCL retain
their native preprocessing (AnaNC Resize224/CenterCrop/Normalize; OFCL
Resize256/CenterCrop, no normalization). OFCL training retains native random
resized crops and horizontal flips. DOCO retains the cached native transform
and adaptation history. These are system comparisons, not representation-
controlled algorithm ablations.

## Small test before expansion

1. Smoke: same supports/class universe, first 32 S and U-eval, 20 novel
   examples (2/class), first 20 clean-known; AnaNC updates once on old supports
   and once on verified novel supports. OFCL uses 1 T0 epoch and 2 T1 epochs
   (the second epoch exercises the native distance-loss branch).
2. Only after shape, class-map, finite-state, source-integrity and frozen-
   backbone checks pass: main small panel above. OFCL fixed 5 T0 epochs and
   20 T1 epochs; no performance-based epoch choice or hyperparameter tuning.
   This is a reduced-budget development test, not a converged 200-epoch
   OFCL benchmark. AnaNC defaults D=5000, reg=100, seed=1.

OFCL default optimizer Adam, lr=0.03, weight_decay=0, clipping=1; original
prompt pool/forward, task masking, and native MOB hyperparameters (M=1,q=.1).
Head width preallocated to 110; tasks are 100 old followed by 10 novel. Only
native unfrozen head/current prompt parameters can update. Future classes
are masked out before acquisition; afterward all 110 compete. No oracle
task label is passed per evaluation sample. Dataset source membership is used
only by the evaluator. Verified novel labels are supplied; discovery is not
tested or claimed.

## DOCO comparison and limits

Report both cached native 1000-way DOCO and an explicitly restricted 100-way
DOCO readout on the same S/U images. The latter masks logits to the old panel
classes for classification and score computation; it does not train a new
classifier. It is the available same-output-universe comparator before U→K,
not the unchanged full-benchmark result. DOCO has no native NINCO class-addition
mechanism; its after-assimilation outcomes are N/A.

DOCO's supervised ImageNet pretraining and cached unlabeled TTA history differ
from AnaNC's DINO pretraining and OFCL's pretrained ViT plus labeled few-shot
training. AnaNC/OFCL receive exactly the same 500 old and 50 new support labels;
DOCO does not consume those labels in its native update. Thus no claim of
equal-supervision causal superiority or native end-to-end TTA equivalence is
allowed, even though shared-test metrics are useful.

## Metrics

- Closed-set clean-known and shifted-known accuracy, each method's own
  predictions; novel 110-way accuracy before/after acquisition, old-class
  accuracy before/after, signed forgetting = before minus after.
- AUROC of higher-is-known score on S versus remaining U; novel-versus-U
  AUROC separately after acquisition.
- DOCO repository H definition: `2 * shifted_accuracy * AUROC /
  (shifted_accuracy + AUROC)`. Report as `h_acc_auroc`, not as open-set
  recognition harmonic accuracy.
- Separately `h_open`: harmonic mean of S correct-and-accepted fraction and
  U rejection, under the explicitly identified operating rule.
- Empirical matched operating point: sorted U-cal higher-is-known scores;
  accept strictly above index n-floor(.05*n)-1. Ties are rejected, ensuring
  at most 49/998 accepted. Thresholds recalculated from U-cal after class
  addition using the same fixed rule. This is empirical, not population risk
  control. OFCL native MOB threshold zero is reported separately.
- Runtime stages, peak allocated GPU memory, host peak working set where
  available; cached DOCO replay timing is not end-to-end adaptation runtime.

N/A denotes unsupported/unexecuted outcomes, never a substituted number.
Result CSVs are generated only from successful executions. New GPU work is
limited to these small tests, with a 10-minute process timeout per run; no
large benchmark or held-out validation is authorized by this protocol.

## Execution notes

- AnaNC's inherited `HF_HOME` pointed to the DOCO cache. The external loader
  now explicitly points to the existing native DINO cache at
  `C:/Users/s2/.cache/huggingface/hub`; offline mode stayed enabled. No weights
  were downloaded or substituted. Its successful smoke took 16.88 s.
- The first OFCL smoke completed training/inference but could not serialize
  resource metrics because `psutil` was absent. The wrapper now reads Windows
  process memory via the standard-library ctypes interface. The preserved
  retry passed in 47.27 s. Neither repair changed an algorithm or dataset.
- Main execution: AnaNC 24.07 s, OFCL 137.50 s. Source hashes and frozen
  backbone checks passed. Old OFCL head rows remained bitwise unchanged
  through T1. These assertions are recorded in the per-run execution JSON.
- OFCL's 110-way output head is initialized for the new task; pretrained
  1000-way head weights do not fit that shape and the native NPZ loader skips
  them. This is the native custom-class behavior, not a reused ImageNet
  classifier. Future class rows are masked at evaluation until acquired.
- AnaNC has a single pooled labeled base update and one incremental update.
  The second executes the original ETF projection branch. No optional APER
  fitting is performed. Both native systems use their own predictions.
- `MOB_Ucal` changes only the evaluator's threshold on the original MOB
  margin; `MOB_native` retains the original distance-versus-radius decision.
  The two rows must not be conflated.
