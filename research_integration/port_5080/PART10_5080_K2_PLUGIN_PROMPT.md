# PART 10 (RTX 5080): K2 as a plug-in for other open-set TTA methods (OSTTA, EATA-UniEnt, STAMP, DOCO native)

Question: is K2 (per-dimension re-standardisation of the reconstructed CLS feature with batch moments, EMA 0.9,
recoloured with source moments) a method-agnostic improvement for open-set continual TTA, or only a fix on top of our
F branch? If it helps consistently on methods we did not design, the paper claim moves from "an improvement of DOCO" to
"a general principle for open-set TTA".

K2 is applied post hoc to each method's per-sample output logits (replay on CPU). The methods themselves are run
exactly as in PART 6 (native A0 preprocessing, native cfg, native evaluator; no P1, no tuning). K2 does not feed back
into the method's adaptation; that is stated in every table ("K2 as an output plug-in").

**GPU permission:** this prompt is explicit GPU permission ONLY for the runs in section 3 that are still missing after
the section 1 inventory. One GPU job of ours at a time; sharing with other users' jobs as in PART 6 (VRAM < 14 GiB,
timings from shared runs not used). Everything else is CPU.

**Continue automatically** after each stage report. Stop only on HARD FAIL, BLOCKED (that method only) or a decision
outside this prompt.

## 0. Fixed rules
- Do not modify DOCO upstream, `imagenet/method/*.py`, `octta_*.py` or native cfgs. Logits are dumped only through the
  read-only wrapper from PART 6 (or a new wrapper file with the same contract), with the PART 6 proof that native
  metrics with and without the wrapper are identical on 1 domain.
- Labels for evaluation only. 5080 numbers only; never mix with 3060 numbers.
- No downloads without permission. No deletion; failed runs go to `failures/`. /mnt/data_recovery is read-only.
- Commit to setup-5080, no npz/pt. Text files LF (check with Python `open(f,'rb').read().count(b'\r\n')`; `grep -c $'\r'`
  can miscount). End commit messages with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`
- Commit `experiment_config.yaml` with amendment **A10** ("PART 10, researcher decision 2026-12-02, before any number;
  K2 output plug-in on OSTTA / EATA-UniEnt / STAMP / DOCO native; primary source moments = A0-matched; decision rule
  section 6 fixed now") before the first replay.

## 1. Inventory (CPU, first)
For each method M in {ostta, eataunient, stamp, doco} and each tier (B1 IN-C sev 5 seed 1, B2 LAION-C intensity 3
seed 1; B3 seeds 2-3 IN-C if present):
- Do per-sample logits + labels + sample ids exist from PART 6 (all 6 OOD streams x all domains)? Check counts, NaN/Inf,
  sample_id_sha256 identical across methods, and that the native summary metrics recomputed from the stored logits match
  the PART 6 native table to 1e-6 (the native score is recomputed with `octta_metrics.py` definitions).
- Write `k2_plugin/INVENTORY.md`: present / missing / failed per (method, tier, stream).
Only missing (method, tier, stream) cells are run on GPU (section 3).

## 2. Validity checks for K2 on a method's logits (CPU, per method, before any number)
- **G-head (head unchanged):** K2 reconstructs f = W⁺(z − b) with the SOURCE head (W, b). Prove from the method code
  (cite file:line) which parameters are adapted, and from a run (hash of head W and b at stream start and end) that the
  head is unchanged. Expected: OSTTA / EATA-UniEnt / STAMP adapt LayerNorm only. If DOCO or any method changes the head
  -> K2 plug-in BLOCKED for that method (reported, not worked around).
- **G-lin (logits are linear in the CLS feature):** relative residual ||(z − b) − W W⁺(z − b)|| / ||z − b|| < 1e-4 for
  ≥ 99.9% of samples. A method whose output is an average of probabilities over views (not of logits), or any other
  non-linear output, fails G-lin -> BLOCKED for that method. STAMP: verify what its output tensor is.
- **G-score:** record each method's native detection score (as in PART 6). If it is a function of the output logits
  only (msp, mls, energy, entropy), it is recomputed on the K2 logits. If it uses anything else (e.g. a method-internal
  score returned by `unpack_model_output`), the "+K2 native score" column is marked n/a and only the energy column is used.
- **G-parity:** K2 replay code is imported from the module that produced the PACE K2 numbers (no reimplementation); on
  our F logits (PART 7/8 stored P1 run, one stream) it reproduces the stored F+K2 H to 1e-6.

### Source moments (primary fixed now)
K2 recolours with source moments (μS, σS) of f. Baselines run with A0 preprocessing, our stats are P1. Primary =
**A0-matched**: compute μS, σS of f = W⁺(z − b) of the SOURCE model (no adaptation) on 300 ImageNet TRAIN images with
the A0 transform. Draw the 300 images with a fixed seed, write the list (path + sha256) to
`k2_plugin/source300_list.csv`, and compute the P1 version on the same list too. Report
||μS(P1, new list) − μS(3060 file)|| / ||σS|| as a sanity value (sampling difference only). Secondary (sensitivity
row, not used for the decision) = transported `source_stats_3060.pt`. Source images only; never target data. This is a
small GPU (or CPU) job: 300 forward passes.

## 3. GPU runs (only what section 1 found missing)
Native as PART 6 (cfg, seed, 5000 ID + 50% OOD, batch 64, 15 continual IN-C domains / 6 LAION-C domains), with the
logit wrapper. Order: ostta, eataunient, stamp, doco; B1 before B2; B3 only if B1 + B2 together took ≤ 24 GPU hours.
STAMP: if any network or SSL env issue appears (the 3060 failed on `SSLKEYLOGFILE` PermissionError from an antivirus),
unset that variable for the process only and record it; never change STAMP code. Resume-safe at domain boundaries;
NaN/Inf, sample count and hash checks per domain.

## 4. Arms (replay, CPU)
Per method M, tier, stream, seed, with the method's own continual logits (K2 state continual over the domains of a
stream, reset at stream start, as PACE):
- **M** (native logits, native score) - from PART 6, must match.
- **M+K2** (K2 logits; class = argmax of K2 logits; score = native score recomputed on K2 logits per G-score).
- **M / energy** and **M+K2 / energy** (score = lse of the respective logits) - the common-score columns.
- **M+K2(3060 stats)** sensitivity row (energy and native score).
Also, for reference only (not a plug-in, does not enter the decision): PACE and F+K2 5080 numbers from PART 7/8.

## 5. Metrics and statistics
- Per domain: ACC, AUROC, H = 2·ACC·AUROC/(ACC+AUROC); stream avg = mean over domains; table avg = mean over 6 streams.
- Unit = (stream, domain) (seed mean when B3 exists). For each method: ΔACC, ΔAUROC, ΔH of M+K2 vs M (native score) and
  of M+K2/energy vs M/energy; wins over units; Wilcoxon p; CI95 by cluster bootstrap over the 6 streams, B 10000.
- Mechanism (descriptive): median σ̂/σS, ||μ̂ − μS|| / ||σS||, mean lse known / unknown, before and after K2, per method.

## 6. Decision (fixed now; thresholds not moved after any number)
"K2 is a general plug-in" (claim G) is SUPPORTED iff, among the methods that pass G-head and G-lin (at least 3 needed;
fewer -> claim G UNDETERMINED):
- (a) IN-C B1, energy columns: M+K2 − M ΔH > 0 with CI95 lower bound > 0 for at least all-but-one of the valid methods;
- (b) LAION-C B2, energy columns: mean ΔH > 0 for at least all-but-one of the valid methods;
- (c) no valid method loses more than 0.5 H on either benchmark with its native score.
Otherwise NOT SUPPORTED: report as "K2 helps our F branch; not a general plug-in", with the per-method numbers.
ACC and AUROC deltas are reported separately in every case (K2 changes both classification and score).

## 7. Outputs (new directory `research_integration/port_5080/PACE_FINAL/10_k2_plugin/`)
- `experiment_config.yaml` (A10), `INVENTORY.md`, `validity_checks.md` (G-head with file:line, G-lin residuals, G-score
  table, G-parity), `source300_list.csv`, `source_moments_report.md`.
- `k2_plugin_per_domain.csv` (method, benchmark, seed, stream, domain, arm, score, ACC, AUROC, H).
- `k2_plugin_summary.csv` (method, benchmark, arm, score, ACC, AUROC, H, ΔACC, ΔAUROC, ΔH, CI95, wins, p).
- `k2_plugin_mechanism.csv`, `validation_report.md`, `reproducibility_manifest.md` (commit, list hashes, commands,
  GPU hours per run, shared/unshared).
- Figures (PDF + PNG 300 dpi, serif, Okabe-Ito, 7.16 in wide): `fig_k2_plugin.pdf` - (a) paired ΔH (M+K2 − M) per
  method with CI95, IN-C and LAION-C side by side, energy and native score as two marker styles; (b) ΔACC vs ΔAUROC per
  method (one point per method x benchmark).
- Append "PART 10 K2 plug-in (A10)" to TIER2_REPORT.md with the decision line.

## 8. Final analysis (answer from the numbers)
1. For which methods does K2 raise H, and is it through ACC, AUROC or both?
2. Does the gain depend on how much the method already adapts its features (e.g. DOCO vs OSTTA)?
3. Do A0-matched and transported 3060 source moments give the same sign?
4. Is claim G supported, not supported or undetermined under section 6?
