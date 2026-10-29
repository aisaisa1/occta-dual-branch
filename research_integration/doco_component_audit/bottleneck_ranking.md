# DOCO Bottleneck Ranking (Top 3)

Ranking question: *which DOCO component, if improved, offers the most scientifically
meaningful and actionable gain?* Ranked by the product of (a) strength of existing
evidence that the failure exists, (b) plausibility that it limits the headline metrics
(ACC / AUROC / H-score), and (c) feasibility of decisive verification with one bounded
experiment — penalized by anything the paper has already ablated.

No DOCO runs, retraining, sweeps, or code modifications were performed to produce this
ranking; all quantitative anchors are recomputed from existing caches or read from the
paper (sources in `failure_evidence_matrix.md` §B).

## Ranking method

Ranking criteria (applied qualitatively, no hidden numeric score): (a) strength of
existing evidence that the failure exists, (b) plausibility that it limits the headline
metrics (ACC / AUROC / H-score), (c) feasibility of decisive verification with one bounded
experiment — with hard exclusions for ALREADY-ABLATED axes (the paper already answered
them) and for rows whose only support is speculation. The ordering is about the *audit's
attention*, not expected effect size (effect sizes are exactly what the diagnostic is for).

---

## #1 — ID/OOD routing: split quality at the native operating point (F1 + F2)

**Component:** C1, the `score → id_mask` path (`doco.py:75-113`).

**Why it ranks first.**
1. **Existence demonstrated, not hypothesized.** The native KMeans split admits an
   adaptation set that is only **69.95% shifted-known (gaussian, gateD)** / **75.42%
   (brightness, p2)** pure, with **FR_S 38.74% / 23.30%** and **FA_U 26.32% / 25.00%**,
   replicated at smoke scale (68.24 / 37.89 / 28.91). These are measurements at the
   algorithm's own operating point — no thresholds, no calibration, no tuning.
2. **The score caps the split.** Routing AUROC 0.7251 (gaussian) with 3/156 batches below
   0.6; prior Gate D independently measured 0.727 and showed the *best* tested S/U score
   on the same cell is entropy at 0.740 — the router is not even using the best available
   signal (that observation supports a **baseline**, see
   `research_direction_decision.md`, not a novelty claim).
3. **It gates every other component.** App. A.2 states the domain factor δ_t is estimated
   "using only likely ID samples"; `L_stat` is computed exclusively on admitted features
   (`doco.py:385-388`); excluded S are inferred with a prompt they did not train
   (`doco.py:264`). Router quality is upstream of C2 (estimation), C4 (propagation), and
   (after batch 1) of itself (`doco.py:79-84` closed loop).
4. **The paper never measures it.** Table 4 toggles module S on/off (single runs,
   no variance) and Fig. 4 is a qualitative t-SNE. There is no purity/recall/FR_S/FA_U,
   no calibration, no oracle-split control anywhere in the paper — so an improvement here
   answers an *open* scientific question rather than re-running an answered ablation.
5. **Decisive verification is cheap and pre-designed** (oracle arm, ~5 min/run;
   `decisive_diagnostic_plan.md`).

**What is NOT yet known (must not be overstated):** whether these error rates actually
move ACC/AUROC/H. The oracle diagnostic exists precisely because compensation may be
robust to them (the paper's Sec. 5.3 "no collapse" argument). The ranking claim is
"*highest priority to test*", not "*proven loss*".

**Evidence: DEMONSTRATED (errors), NEEDS-EVIDENCE (causal cost).**

---

## #2 — The contamination / exclusion channels through which routing errors bite (F3 + F4)

**Component:** interaction C1 × C2 (admission composition → alignment target → prediction).

**Why it ranks second.**
1. Both channels are **mechanically observed** and their *composition* is measured:
   ~25-30% of every adaptation set is unknown (FA_U), while the excluded shifted-known
   are the hardest samples (S accuracy 81.07% admitted vs 33.14% excluded, gateD;
   88.14% vs 52.62%, p2). The prompt is therefore fit on an easier-than-average,
   ~30%-contaminated subset.
2. It is the **scientifically sharp** version of the routing story: "is DOCO's alignment
   actually poisoned by unknowns, and does excluding the hardest shifted-known cost
   accuracy?" — the paper's firewall claims (R prevents OOD semantics from being aligned
   to source; "avoids back-propagating through likely OOD") are *conditional on admission
   quality* and were never tested at this granularity.
3. **Its verdict comes nearly free:** arms A2a (`include-S`) and A2b (`exclude-U`) of the
   same bounded diagnostic decompose the total oracle gap into the two channels, for
   +2 runs at ~5 min each.
4. If confirmed, this channel is where a genuinely principled improvement lives
   (robust/contamination-aware estimation, posterior-weighted admission) — see the
   novelty boundary in `research_direction_decision.md`.

**What is NOT yet known:** whether `L_stat` under ~26% unknown contamination degrades
predictions at all — the regularizer may be sufficient protection (paper's argument).
Status: **HYPOTHESIS for harm; DEMONSTRATED for composition; verifiable in the diagnostic.**

---

## #3 — Closed-loop routing dynamics: prompted scores + 512-score pool staleness (F5)

**Component:** C1's non-stationarity across time (within and across domains).

**Why it ranks third (and not higher).**
1. **Mechanism is code-verified:** after the first adaptation, routing scores are computed
   *with the prompt* (`doco.py:79-84`) and KMeans runs over a 512-sample history
   (`doco.py:51,96-99`) that mixes pre- and post-update score regimes — while the paper's
   Algorithm 1 specifies current-batch KMeans on raw scores for t=1 / prompted scores for
   t≥2, with no pooling, and App. B.3 explicitly says the FIFO buffer is "disabled in all
   main results". This is a real code/paper divergence in the router's temporal behavior.
2. **But the observable dynamics are weak:** within a single domain, FR_S vs batch index
   correlates only +0.13 (gaussian) / −0.19 (brightness), FA_U +0.04 / +0.20, and only
   3/156 batches drop below AUROC 0.6 — i.e. no strong monotonic degradation within a
   cell **[OBS-DATA]**. The pool-staleness effect is untested, and the cross-domain
   version (the more interesting one, given persistent state via
   `octta_main.py:29-40,61-69`) has **no traces at all** (trace runs are single-domain;
   official 15-corruption logs are aggregate-only).
3. Verification is more expensive than #1/#2 (requires a ≥2-domain instrumented run or a
   pool-vs-batch measurement run — both need approval and are outside this audit's
   no-rerun scope).

**Evidence: HYPOTHESIS (mechanism) + NEEDS-EVIDENCE (dynamics); weak negative evidence
within cells.** Improving the router (#1) partly subsumes this (a router whose score is
computed in a stationary reference space would reduce loop sensitivity), which is a
further reason to sequence it first.

---

## Explicitly below the cut

| Candidate | Why not ranked |
|---|---|
| Prompt-lifecycle quirks (EMA near no-op, write-only stats, per-batch optimizer reset, F8) | Divergences are code-verified but inert-looking (write-only slots); **no evidence of harm**; would be a speculative target |
| Cross-domain negative transfer / transitions (F9) | **NEEDS-EVIDENCE** — no routing traces across transitions exist; testing needs a multi-domain run; paper's App. A.3 and Fig. 5 report *positive* transfer at outcome level |
| Propagation timing / branch misallocation (F10) | Module O already shown worth +4.2 H (Table 4); per-branch harm unmeasured but plausibly downstream of #1 (misrouting determines who lands in which branch) |
| First-batch ID prediction divergence (F11) | One batch of 156; negligible prior |
| Evaluation-score choice (F12) | **ALREADY-ABLATED** — paper Table 12 (all four scores rank DOCO best, H 68.45-70.10) |
| OOD ratio κ / severity / batch size / β×L / source count / order / module removal / compute (F13-14) | **ALREADY-ABLATED** — C.2, Table 11, Fig. 7a-c, Fig. 5b, Table 4, Table 5 |
| Source-statistics quality (300 samples, entropy filter) | No evidence of a problem; Fig. 7c shows performance vs source-sample count with a plateau; low prior |

## Sequencing consequence

1. Run the oracle diagnostic (`decisive_diagnostic_plan.md`) → resolves #1 and #2
   (total gap + channel decomposition).
2. If the gate passes → implement improvement on the score→mask path, judged against the
   simplest existing baselines (`research_direction_decision.md`).
3. If the gate fails → #1/#2 die as targets (compensation demonstrably tolerates the
   observed split errors on this cell), and attention moves to #3, which requires its own
   (future, approval-gated) transition-trace evidence before any implementation.

This ranking states priorities for *testing*, never established causal losses; every
unmeasured consequence is labeled [HYPOTHESIS] or [NEEDS-EVIDENCE] above and in
`failure_evidence_matrix.md`.
