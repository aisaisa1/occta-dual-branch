# PART 10B (RTX 5080): coupled vs decoupled K2 as a plug-in for other open-set TTA methods

Revision of `PART10_5080_K2_PLUGIN_PROMPT.md` (amendment **A10b**, researcher decision 2026-12-11, written before any
PART 10 / 10B number is seen by the researcher). PART 10 is kept unchanged as a file; everything below that differs from
it takes precedence. Reports in Indonesian; this prompt in English.

## Why this revision
PACE's claimed novelty is the **decoupling of populations**: prompt optimisation uses only the routed-known samples,
while K2 calibration estimates its moments on the **whole batch**, unknowns included (sec_experiments_id.tex l. 94-95;
the mixture proposition in sec_theory_k2.tex explains why the unknowns are needed). PART 10 only asks "does K2 help
other methods?" (M vs M+K2). That cannot separate *K2 as a calibration trick* from *decoupling as a principle*.

PART 10B adds, for every comparator, a **coupled** K2 whose moments come from the same samples the method itself
selects for adaptation, a **size-matched decoupled** control, and diagnostic populations. The question becomes:

> Within the same method and the same logits, does estimating K2 on the whole batch (decoupled) beat estimating it on
> the method's own adaptation subset (coupled), and is that due to composition rather than sample size?

## 0. Fixed rules (unchanged from PART 10 unless stated)
- Do not modify DOCO upstream, `imagenet/method/*.py`, `octta_*.py` or native cfgs. All recording is done from a new
  read-only wrapper file (hooks, attribute reads, module-namespace patching of a library class with a recording
  subclass). The wrapper must not change any tensor, RNG draw or call order of the method.
- Labels for evaluation and clearly marked diagnostic arms only. 5080 numbers only; never mix with 3060 numbers.
- No downloads without permission. No deletion; failed runs go to `failures/`. /mnt/data_recovery is read-only.
- Comparators run native A0 preprocessing and native cfg (no P1, no tuning).
- Commit to setup-5080, no npz/pt. Text files LF (check with Python `open(f,'rb').read().count(b'\r\n')`).
  End commit messages with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`
- Commit `experiment_config.yaml` with amendment **A10b** (this file's sha256, arms of section 4, decision rule of
  section 6) **before the first replay**. If any PART 10 number already exists on the 5080, record in A10b which
  files exist and that claim G was already computed; claim D (section 6) is still new and frozen here.
- **GPU:** this prompt grants GPU use only when the researcher hands it over for execution, and then only for the runs
  in section 3. One GPU job of ours at a time; sharing with other users' jobs as in PART 6 (VRAM < 14 GiB; timings from
  shared runs not used). Everything else is CPU. Continue automatically after each stage report; stop only on HARD
  FAIL, BLOCKED (that method only) or a decision outside this prompt.

## 1. Inventory (CPU, first)
As PART 10 section 1, for M in {ostta, eataunient, stamp, doco}, tiers B1 (IN-C sev 5, seed 1, 6 OOD streams x 15
domains), B2 (LAION-C intensity 3, seed 1, 6 streams), B3 (IN-C seeds 2-3, optional). Additionally record:
- whether PART 10 outputs exist (`PACE_FINAL/10_k2_plugin/`) and which numbers they contain;
- that **no stored PART 6 run contains selection masks** (expected: none do). Therefore every (method, tier) cell of
  10B needs one re-run with the recording wrapper (section 3). PART 6 logits are used only for the parity check.

## 2. Validity checks (CPU unless stated; per method, before any number)
PART 10 gates **G-head**, **G-lin**, **G-score**, **G-parity** apply unchanged. New or changed gates:

### G-mask: the coupled population is exactly the method's adaptation subset
The coupled set S_t^M is "the samples whose entropy enters the method's *known / ID* adaptation term at step t", as the
code computes it. From the code in this repo (verify each line again on the 5080 copy and cite file:line):

| M | cfg in use | S_t^M (hard mask) | how it is recorded |
|---|---|---|---|
| doco | `ood_doco.yaml` | `id_mask` returned by `_predict_id_mask` (KMeans on pooled cosine OOD scores), `doco.py` ~l. 102-137 | wrap the bound method `_predict_id_mask` on the instance and store its return value |
| ostta | `criterion="ent"` (`octta_methods.py` l. 234) | `values >= values0`, i.e. adapted-model prob of the source-model argmax class >= source-model max prob, `ostta.py` ~l. 76-83, 117 | forward hooks on `model0` and `model` record both outputs; mask recomputed with the same expression |
| eataunient | `EATA_UNIENT_CRITERION` default `ent_unf` (`conf.py` l. 171; confirm `ood_eataunient.yaml` has no override) | ids1 ∩ ids2: weighted entropy `entropys * w_ID < e_margin`, then redundancy filter `|cos(current_model_probs, p)| < d_margin`, `eata_unient.py` ~l. 165-216 | patch `eata_unient.GaussianMixture` in the module namespace with a subclass that records `predict_proba` and `means_`; read `current_model_probs` before each call; recompute ids1, ids2 |
| stamp | `STAMP.ALPHA 0.8`, `NUM_AUG 15` | memory admission `entropy(mean_views_softmax) < margin`, `stamp.py` l. 198-201 (1000-class branch) | exactly recomputable from the returned output; also record the origin-view logits (see G-lin below) |

Gate: per batch, the recorded mask size equals the method's own counter where one exists (EATA
`num_samples_update_1/2`; STAMP memory append count; DOCO id-mask size from its log). Any mismatch -> BLOCKED for that
method. A soft variant for eataunient (weights w_ID) is recorded and reported, not used for the decision.

### G-lin for STAMP
STAMP's returned output is the **mean of softmax over 1 + 15 views** and is not linear in the CLS feature, so the
native output fails G-lin. Record the **origin-view logits** (first `self.model` call inside each `STAMP.forward`, via
a forward hook; the call in `adapt()` is excluded). STAMP enters 10B as **STAMP-o** (origin-view logits): all K2 arms
and the "no K2" reference for claim D use these logits. STAMP's native row is reported next to it, and STAMP-o vs
native is reported, but STAMP-o is never presented as STAMP native.

### G-native (determinism, replaces the PART 10 1e-6 parity where it cannot hold)
On 1 domain of one stream, run the method with and without the recording wrapper: native metrics must be identical.
`GaussianMixture` and `KMeans` may be seeded or unseeded in the native code; record which. If wrapper-off reruns
themselves are not bit-identical (unseeded clustering), then (i) record the spread over 2 wrapper-off reruns, (ii) the
wrapper-on vs wrapper-off difference must lie within that spread, and (iii) **all 10B arms use the logits of the
wrapper run**, so the comparisons stay paired. The difference from the stored PART 6 numbers is reported, not hidden.

## 3. GPU runs
For each method in order doco, ostta, eataunient, stamp: B1 then B2 with the recording wrapper, native cfg, seed,
5000 ID + 50% OOD, batch 64, continual over the domains of a stream, reset only at stream start. B3 only if B1 + B2
together took <= 24 GPU hours. Dump per batch: logits (STAMP: native output and origin-view logits), sample ids,
labels, the mask(s) of G-mask, and the method's counters. Resume-safe at domain boundaries; NaN/Inf, sample count and
hash checks per domain. STAMP SSL env issue: as PART 10.

## 4. Arms (replay, CPU)
K2 code is imported from the module that produced the PACE K2 numbers (G-parity). The transform is applied to **every**
sample in every arm; arms differ **only in the population used to update the EMA moments** (exactly as the population
table of the paper). EMA rho 0.9, initialisation as in the PACE K2 code, state continual over a stream, reset at
stream start. If a population has fewer than 2 samples in a batch, the EMA is not updated for that batch (count these
batches per arm). Source moments: A0-matched 300 ImageNet-train list (PART 10 section 2); 3060 stats as a sensitivity
row only.

Per method M (STAMP: M = STAMP-o), tier, stream, seed:

| arm | population for K2 moments at batch t | role |
|---|---|---|
| M | no K2 | reference |
| M+K2-dec | whole batch (64) | decoupled = PACE principle (= PART 10 M+K2) |
| M+K2-cpl | S_t^M (method's own adaptation subset) | coupled |
| M+K2-dec-N | uniform random subset of the whole batch of size \|S_t^M\| (numpy seed 0, fixed per batch index) | size-matched decoupled control |
| M+K2-rej | complement of S_t^M | diagnostic (mostly unknown) |
| M+K2-oracleK | true known samples (labels) | diagnostic oracle, marked |

Scores: energy (lse of the arm's logits) for all arms = the decision column; the method's native score recomputed on
the arm's logits where G-score allows. Class = argmax of the arm's logits.

## 5. Metrics and statistics
- Per domain: ACC, AUROC, H = 2·ACC·AUROC/(ACC+AUROC); stream avg = mean over domains; table avg = mean over 6 streams.
- Unit = (stream, domain), seed mean when B3 exists. Paired contrasts per method: dec - cpl, dec-N - cpl, dec - M,
  cpl - M; mean dH, dACC, dAUROC, wins over units, Wilcoxon p, CI95 by cluster bootstrap over the 6 streams, B 10000,
  seed 0.
- Mechanism (descriptive; labels used only here): per arm and method, mean |S_t| (N_eff) and the true unknown fraction
  pi_U of the estimation population; median sigma_hat/sigma_S; ||mu_hat - mu_S|| / ||sigma_S||; mean energy of known
  and of unknown before and after K2. The paper's mixture proposition predicts a larger known-unknown energy gap when the
  population's unknown fraction is larger; report the per-method rank correlation between pi_U of the population and
  dAUROC vs M (descriptive, no test).

## 6. Decision (fixed now; thresholds not moved after any number)
Valid methods = those passing G-head, G-lin (STAMP via STAMP-o), G-mask, G-native. Fewer than 3 valid -> both claims
UNDETERMINED (report per-method numbers).

**Claim D (decoupling, primary for the paper)** is SUPPORTED iff, on the energy columns:
- (D1) IN-C B1: dec-N - cpl mean dH > 0 with CI95 lower bound > 0 for at least all-but-one valid method
  (composition effect at equal sample size);
- (D2) IN-C B1: dec - cpl mean dH > 0 for every valid method;
- (D3) LAION-C B2: dec - cpl mean dH > 0 for at least all-but-one valid method.
If D2 and D3 hold but D1 fails: report "decoupled beats coupled, but the gain is not separable from sample size"
(claim D NOT SUPPORTED as a composition claim). Otherwise NOT SUPPORTED.

**Claim G (general plug-in)**: PART 10 section 6 unchanged, computed on dec vs M (STAMP-o for STAMP).

ACC and AUROC deltas are reported separately in every case. The PACE row (its own F+K2, from PART 7/8 or PACE_FINAL)
and the existing PACE population table are shown as reference only; they do not enter either decision.

## 7. Outputs (new directory `research_integration/port_5080/PACE_FINAL/10b_k2_decoupled_plugin/`)
- `experiment_config.yaml` (A10b), `INVENTORY.md`, `validity_checks.md` (G-head, G-lin, G-score, G-parity, G-mask with
  file:line and per-batch counter match, G-native), `source300_list.csv`, `source_moments_report.md`, the wrapper file
  and its sha256.
- `k2_dec_per_domain.csv` (method, benchmark, seed, stream, domain, arm, score, ACC, AUROC, H, N_eff, pi_U,
  skipped_batches).
- `k2_dec_summary.csv` (method, benchmark, contrast, score, dACC, dAUROC, dH, CI95, wins, p).
- `k2_dec_mechanism.csv`, `validation_report.md`, `reproducibility_manifest.md` (commit, hashes, commands, GPU hours
  per run, shared/unshared).
- Figures (PDF + PNG 300 dpi, serif, Okabe-Ito, 7.16 in wide), `fig_k2_decoupled.pdf`:
  (a) per method, H of M, M+K2-cpl, M+K2-dec-N, M+K2-dec (IN-C and LAION-C side by side, CI95 on the contrasts);
  (b) pi_U of the estimation population vs dAUROC vs M, one point per (method, arm, benchmark).
- Paper table draft `tab_k2_decoupled.tex`: rows = methods; columns = native, +K2 coupled, +K2 decoupled,
  Δ(dec - cpl) for IN-C and LAION-C (H, with AUROC in a second block), footnote "K2 as an output plug-in; it does not
  feed back into the method's adaptation; STAMP uses origin-view logits".
- Append "PART 10B coupled vs decoupled K2 (A10b)" to TIER2_REPORT.md with both decision lines.

## 8. Final analysis (answer from the numbers)
1. For each method: does decoupled beat coupled, and through ACC, AUROC or both?
2. Does the size-matched control show the gain comes from composition (unknowns in the population) rather than N?
3. Is the gain ordered by the unknown fraction of the population, as the mixture proposition predicts?
4. Does the coupled subset of each method actually contain fewer unknowns than the batch (pi_U of S_t^M vs 0.5)?
5. Claims D and G: supported, not supported or undetermined under section 6.
6. Limitation to state in the paper whatever the outcome: K2 here is post hoc on the method's logits and does not change
   the method's adaptation path; an in-loop variant is future work.
