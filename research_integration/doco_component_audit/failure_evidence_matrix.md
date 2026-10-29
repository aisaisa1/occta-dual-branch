# DOCO Failure Evidence Matrix

Companion to `component_mechanisms.md`. One row per candidate failure mode of the original
DOCO algorithm. Status labels are assigned strictly:

- **DEMONSTRATED** — measured in existing repository artifacts (source cited); the *fact of
  the failure signal* is established, not necessarily its causal cost on final metrics.
- **ALREADY-ABLATED** — the paper already evaluates this axis; not a knowledge gap, hence
  not an actionable research direction.
- **HYPOTHESIS** — mechanism verified in code/paper, consequence not measured anywhere.
- **NEEDS-EVIDENCE** — neither mechanism-specific consequence nor prior measurement exists;
  a named measurement is required first.

No DOCO runs, retraining, VLM inference, sweeps, or code changes were performed.
Numbers marked ↺ were recomputed post-hoc from certified caches using the definitions in
`component_mechanisms.md` §0.1.

## A. Failure matrix

| # | Component | Failure mode (precise) | Mechanism (code) | Existing evidence | Status | Paper coverage | Missing evidence |
|---|---|---|---|---|---|---|---|
| F1 | C1 routing | Hard split misclassifies a large share of samples at the native operating point: ~30% of the adaptation set is unknown and ~23-39% of shifted-known is excluded | `doco.py:94-106` unsupervised KMeans over pooled scores | ↺ gateD purity 69.95%, FA_U 26.32%, FR_S 38.74%; p2 purity 75.42%, FA_U 25.00%, FR_S 23.30%; gateC 68.24/28.91/37.89 (3 cells); degraded ksu run FR_S 67.0%, FA_U 19.5% | **DEMONSTRATED** (existence of errors) | Table 4 removes S as a module; Fig. 4 qualitative t-SNE; **split quality never quantified** | Causal cost on ACC/AUROC/H → oracle-split arm (`decisive_diagnostic_plan.md`) |
| F2 | C1 routing | Routing score itself caps achievable split quality (AUROC ≈ 0.73 on gaussian, 3/156 batches < 0.6) | score = (1 − max_cos)·100 to frozen head (`doco.py:75-92,112`) | ↺ routing AUROC 0.7251 / 0.8248 / 0.7148 (gateD/p2/gateC); prior Gate D `D0_routing 0.727`, best tested score on cell = entropy 0.740 | **DEMONSTRATED** (signal quality) | no routing AUROC reported anywhere in paper | Whether a stronger/better-used score changes outcomes (score swap is a *baseline*, not a contribution) |
| F3 | C1→C2 interaction | Unknown samples admitted into `x_id` contaminate the source-statistics alignment target (paper's firewall assumes admission quality) | `L_stat` computed only over admitted set (`doco.py:385-388`); App. A.2 "estimate δ_t using only likely ID" | FA_U ≈ 25-26% in both full trace cells ↺; paper's contamination argument (Sec. 5.3, App. A.2) is conditional and untested at this granularity | **HYPOTHESIS** (mechanism + composition observed; harm unmeasured) | R on/off in Table 4 (+1.6 H); no contamination-rate reporting | `exclude-U` oracle arm (A2b) in the diagnostic plan |
| F4 | C1→C2 interaction | Shifted-known excluded from adaptation are precisely the hardest samples, so the prompt is fit on the already-easy subpopulation (selection bias) | admission gate `doco.py:115,248` | ↺ S accuracy admitted 81.07% vs excluded 33.14% (gateD), 88.14% vs 52.62% (p2); FR_S 23-39% | **DEMONSTRATED** (asymmetry); benefit-of-inclusion = **HYPOTHESIS** | none | `include-S` oracle arm (A2a) in the diagnostic plan |
| F5 | C1 closed loop | Adaptation-conditioned routing feedback: after batch 1, routing features are produced by the prompt that admission errors helped train; 512-score pool mixes stale score regimes | prompted routing features `doco.py:79-84`; pool `doco.py:51,96` vs paper batch-only KMeans | Mechanics verified; within-cell drift weak (FR_S–batch corr +0.13/−0.19; 3/156 batches AUROC<0.6 in gateD) ↺ | **HYPOTHESIS** (mechanism observed; dynamics largely unsupported within a cell) | **not evaluated** (App. B.3 FIFO described as disabled in main results) | Cross-transition routing traces (needs ≥2-domain instrumented run); pool-vs-batch measurement run |
| F6 | C2 compensation | Non-robust (plain L2 norm) point estimation of (μ,σ) under ~25-30% contamination has unbounded influence | `doco.py:385-388` | FA_U composition ↺; no robust-estimation comparison anywhere | **HYPOTHESIS** | Table 4 (R on/off) only; robustness never studied | Requires F3's causal verdict first (robustness fix is pointless if contamination is harmless) |
| F7 | C2 compensation | Per-sample harm/benefit of the compensated prompt is unknown (aggregate scorers improve, individual samples may regress) | prompt inference paths `doco.py:205-219` | Gate E pool-level: NCM comp improves most readouts but purity 0.903→0.812; D3 response deltas ≈ chance (0.527/0.566) | **DEMONSTRATED** (aggregate effects only); per-sample harm = **NEEDS-EVIDENCE** | Fig. 8 qualitative; no per-sample counterfactuals | Retrospective raw-vs-comp logits exist in `gateD_stream_cache.npz` but with documented temporal mismatch (`gate_e_assimilation.md`) |
| F8 | C3 prompt lifecycle | "EMA" update as written keeps 0.1% of history (α=0.999 weights the *new* value), i.e. near no-op smoothing; stats slots [0]/[1] write-only; optimizer moments reset every batch | `doco.py:65-73,143,56-57` | Code-verified arithmetic; paper has 0 occurrences of EMA/exponential/momentum | **HYPOTHESIS** (divergence verified; no performance evidence either way) | EMA absent from paper; App. A.3 supports prompt transfer positively | Not worth a run until F1-F4 verdicts are in (inert slots suggest low prior impact) |
| F9 | C3 prompt lifecycle | Cross-domain negative transfer / routing degradation after corruption transitions (state persists, no reset between domains) | `octta_main.py:29-40,61-69` | Paper Fig. 5a/5b (outcomes OK, order-robust); App. A.3 (first-batch alignment transfers); no routing traces across transitions | **NEEDS-EVIDENCE** | outcome-level yes, mechanism-level no | Bounded instrumented run spanning ≥2 corruptions (approval required; out of scope for this audit) |
| F10 | C4 propagation | Misallocated compensation timing: excluded S inferred with a prompt they did not train; admitted U did train it | ID pre-step / OOD post-step (`doco.py:257-264`) matches Algorithm 1 L16-18 | Mechanics verified; module O worth +4.2 H in Table 4; no branch-stratified readout | **HYPOTHESIS** | Table 4 module removal only | Branch × true-state stratified accuracy from existing per-sample caches (retrospective, cheap) |
| F11 | C4 / protocol | First-batch ID predictions differ from paper spec (prompted outputs vs raw model) | `doco.py:170-203` vs Algorithm 1 L6 | Code+paper verified | **HYPOTHESIS** (one batch only; low prior impact) | not discussed | Subsumed by any first-batch comparison in the diagnostic (aggregate check) |
| F12 | Evaluation score | Choice of post-hoc OOD score changes conclusions | `octta_metrics.py:150-152` | Paper Table 12: DOCO 69.57/69.38/70.10/68.45 H across Ent/MLS/Energy/MSP | **ALREADY-ABLATED** | Table 12 | — |
| F13 | Protocol | OOD ratio κ, severity, batch size, β×L, source-sample count, domain order, module removal | config axes | Paper C.2 (Tables 6-10), Table 11, Fig. 7a-c, Fig. 5b, Table 4; Fig. 6 | **ALREADY-ABLATED** | extensive | — |
| F14 | Compute | Adaptation overhead | — | Paper Table 5 (14.7/16.6 GB, 2.1/1.9 s) | **ALREADY-ABLATED** | Table 5 | — |

## B. Recovered measurements (all ↺ from existing caches; nothing re-executed)

Native operating point = the algorithm's own KMeans split (no thresholds, no tuning).

| Metric | gateD `gaussian_noise` 5k+5k seed1 | p2 `brightness` 5k+5k seed1 | gateC smoke 512+512 | ksu diagnostic (degraded: 8 src samples, 600 cohort) |
|---|---|---|---|---|
| Analysed samples (batches) | 9984 (156) | 9984 (156) | 1024 (16) | 600 (K/S/U = 200/200/200) |
| Admitted share | 43.79% | 50.85% | 45.51% | 35.8% (215/600, mixed K+S+U cohort) |
| Purity (S \| admitted) | **69.95%** | **75.42%** | 68.24% | n/a (cohort includes clean K; not cell-comparable) |
| FR_S | **38.74%** | **23.30%** | 37.89% | 67.0% |
| FA_U | **26.32%** | **25.00%** | 28.91% | 19.5% |
| Routing AUROC | 0.7251 (S vs U) | 0.8248 (S vs U) | 0.7148 (S vs U) | 0.6524 (`AUROC_S_U`) |
| Per-batch AUROC min | 0.5616 | 0.6907 | 0.5941 | — |
| S acc admitted / excluded | 81.07 / 33.14 | 88.14 / 52.62 | 80.50 / 29.90 | — |
| `loss_adapt < loss_raw` batches | 156/156 | 156/156 | 16/16 | — |

Footnote: ksu values read directly from `research/doco_ksu_diagnostic/metrics.json`
(`FR_S 0.67` = 134/200 shifted-known routed OOD; `FA_U 0.195` = 39/200 unknown routed ID;
admitted share = (110+66+39)/600 across its K/S/U cohorts). Because its cohorts differ
(clean known classes included) and its source statistics come from only 8 samples, it is
reported only as a degraded-config reference, not a cell-comparable measurement.

Consistency anchors: gateD S-accuracy 62.50% = official reproduction
`[gaussian_noise5]: ACC=62.50%`; recomputed routing AUROC 0.7251 ≈ prior Gate D report
`D0_routing 0.727`. Prior Gate D operating-point numbers at a *calibrated* rule
(dev-cal, FA_U≤5%): FR_S 0.786 — a different quantity (threshold rule) from the native
KMeans FR_S 38.74% above; both are reported by their own definition, not interchangeable.

## C. What the paper already evaluates (so this audit does not re-propose it)

Table 4 (S/O/R modules, single runs), Table 11 (severity), Tables 6-10 & Fig. 6 (OOD ratio),
Fig. 7a (β × prompt count), Fig. 7b (batch size), Fig. 7c/Fig. 14 (source-sample count),
Fig. 5a (per-domain accuracy), Fig. 5b (order robustness), App. A.3 + Figs. 11-12
(first-batch L_stat transfer), App. B.3 (small-batch stabilizers), Table 5 (compute),
Table 12 (evaluation-score choice), C.2 (OOD percentage), C.3 (severity detail),
C.4 (score measurement), Fig. 8 (Grad-CAM), Fig. 9 (design diagram).

**Not evaluated by the paper (the audit's contribution):** split purity/recall/FR_S/FA_U at
the native operating point, routing calibration, oracle-split control, per-batch routing
trajectories, routing across domain transitions, contamination rate of the alignment set,
per-sample compensation benefit/harm, EMA/optimizer-state semantics (absent from paper),
pool-vs-batch KMeans (code does pooling; paper specifies batch-only).

## D. Rows driving the ranking (`bottleneck_ranking.md`)

F1 + F2 (split errors exist, score-limited) → ranked #1;
F3 + F4 (contamination / exclusion channels — the mechanism through which F1 would bite;
decomposable by arms A2a/A2b of the diagnostic) → ranked #2;
F5 (closed loop + pool staleness) → ranked #3 (mechanism observed, dynamics unmeasured,
within-cell trend evidence weak);
F8/F9/F10 (lifecycle, transitions, propagation timing) → below the cut (HYPOTHESIS /
NEEDS-EVIDENCE with costly tests);
F12-F14 → excluded as ALREADY-ABLATED.
