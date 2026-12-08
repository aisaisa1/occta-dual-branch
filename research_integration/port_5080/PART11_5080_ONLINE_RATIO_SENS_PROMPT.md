# PART 11 (RTX 5080): online-vs-replay check, cost of 4 configs, full-PACE unknown-ratio figure, rho/delta sensitivity

Researcher approval 2026-12-08: PREREG_ONLINE.md approved, including the ON-R / ON-N split and its thresholds. This
prompt is explicit GPU permission for section A and, only if time allows, section D. Sections B and C are CPU only.
One GPU job of ours at a time; GPU must be idle (`nvidia-smi`, no other process) for every timed run in A3.

Read first, on main: `research_integration/port_5080/AUDIT_ICIP/AUDIT_ICIP.md` and `PREREG_ONLINE.md`. They hold the
audited facts:
- replay logits are stored as fp16 (`run_sm8.py:378`, `dino_list_infer.py:99`);
- system VRAM/time in the paper are sums of separately measured components (`tables_part2.py:232-233`);
- DINOv2 is measured offline at batch 128.

Order: **A → B → C**, with **D** optional and last on the GPU. B and C may run on the CPU while D uses the GPU.
Continue automatically after each stage report. Stop only on HARD FAIL, BLOCKED (that section only), or a decision
outside this prompt.

## 0. Fixed rules
- Do not modify DOCO upstream, `imagenet/method/*.py`, `octta_*.py`, native cfgs, `strong_method/run_sm8.py`, or any
  frozen file. New code only, importing the frozen modules (no reimplementation of DOCO, K2, LOGP, RunningZ).
- 5080 numbers only. **No 3060 file, number or figure may be read or used.**
- Labels for evaluation only.
- No downloads. No deletion; failed runs go to `failures/`.
- Commit to setup-5080, no npz/pt. Text files LF: check with Python `open(f,'rb').read().count(b'\r\n')`, because
  `grep -c $'\r'` miscounts.
- End commit messages with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`
- Before any number, commit `PACE_FINAL/experiment_config.yaml` amendment **A11**: "PART 11, researcher decision
  2026-12-08; A = PREREG_ONLINE.md verbatim; B exploratory seed 1 (+ seeds 2-3 if D runs); C sensitivity on LAION-C,
  defaults never changed; rules in this prompt fixed now". Copy PREREG_ONLINE.md unchanged to
  `PACE_FINAL/13_online/PREREG_ONLINE.md` in the same commit.

## A. Online PACE vs replay, and online cost (GPU, about 2-2.5 h)

Follow `PREREG_ONLINE.md` exactly. The essentials, which must not be relaxed:

**A1. Code.** Write `research_integration/port_5080/online/pace_online.py`. In one process, per batch of 64:
1. the frozen run_sm8 harness PO_LR path (or A0 for the DOCO configs);
2. then K2;
3. then DINOv2-L lc forward on the **same 64 images**;
4. then LOGP + RunningZ.

Two modes:
- **ON-R:** ViT and DINOv2 logits are rounded to fp16 right after the forward, and K2 runs in float64 on W⁺(z − b),
  exactly as replay.
- **ON-N:** no rounding; K2 runs on the fp32 CLS feature taken by a read-only forward hook on the head input.

Data: ImageNet-C sev 5, stream **Textures**, seed 1, 15 domains continual.

**A2. Gates.**
- **G0:** ON-R PO_LR logits of domain 0, after fp16, are bitwise equal to the stored replay `outputs.npz`. If not,
  STOP A.
- **G1:** report DINOv2 batch-64 vs cached batch-128 on domain 0: max |Δ| in fp32 and the number of differing fp16
  elements.
- **G2:** no NaN/Inf; sample count and `sample_id_sha256` match per domain.

**A2'. Pass criteria** (from PREREG_ONLINE.md §6; fixed):
- **ON-R:**
  - max |Δ| ≤ 1e-5 for the ViT+K2 logits and for the score S, and fused argmax 100% equal, in all 15 domains.
  - Exception: DINOv2 logits may differ by ≤ 1 fp16 ulp. When they do, ON-R passes if |ΔACC|, |ΔAUROC|, |ΔH| ≤ 0.01 pp
    and argmax agreement ≥ 99.99%.
- **ON-N:**
  - fused argmax ≥ 99.9% equal;
  - stream-mean |ΔACC|, |ΔAUROC|, |ΔH| ≤ 0.05 pp;
  - no domain with |ΔH| > 0.15 pp.

**A3. Cost of 4 configs, online, mode ON-N.**
- Configs: DOCO+P1 (A0), PACE ViT-only (PO_LR + K2), DOCO+DINOv2 (A0 + DINOv2 + fusion), PACE full
  (PO_LR + K2 + DINOv2 + fusion).
- Domain: Textures domain 01 (shot_noise), each run starting from the stored domain-00 boundary state of its
  trajectory (A0 or PO_LR).
- Procedure per run:
  1. Start a fresh process and load the models.
  2. Call `torch.cuda.synchronize()` and `torch.cuda.reset_peak_memory_stats()`.
  3. Run batch 0 as warm-up (not timed).
  4. Time batches 1-155 from a synchronized start to a synchronized end.
  5. Read `max_memory_reserved` and `max_memory_allocated`.
- Order: 3 repeats per config, configs rotated by a 4×4 Latin square (first 3 rows).
- Report mean ± std over the 3 repeats:
  - wall s/domain (including loading, as the harness does);
  - GPU-compute s (sum of synchronized per-batch intervals);
  - ms/image;
  - peak reserved GiB and peak allocated GiB.

**A4. Accumulated tensors.**
- Log `torch.cuda.memory_allocated()` after every batch in the A3 runs. Growth > 64 MiB from batch 1 to batch 155 =
  "accumulating".
- If found, report the source using `torch.cuda.memory_snapshot()` on one extra, untimed run.
- **Do not fix anything.** The AUDIT found no such tensor; the PersistentAdamW state is about 0.1 MB.

**Outputs** in `PACE_FINAL/13_online/`:
- `ONLINE_CHECK.md` (gates, comparison table, per-mode verdict, cost table, tensor finding, and one paragraph on
  whether the paper's replay numbers and summed-component costs can stand);
- `online_vs_replay_per_domain.csv`;
- `cost_online.csv` (one row per run, plus summary rows).

## B. Fig 2(b): K2 effect vs unknown ratio, ViT-only and full PACE (CPU, about 30 min; seed 1)

**B1. Data.**
- ViT-only:
  - F and F+K2 all-target at r 0.10/0.25/0.50/0.75/0.90 from `PACE_FINAL/05_unknown_ratio/e5a_per_domain.csv`;
  - r 0.75/0.90 come from PART 7, non-native: knowns reduced, unknowns about 5000.
- Full PACE:
  - S1 = A101 F+DINOv2 (= PACE without K2) and S2 = A111 PACE at r 0.10/0.25/0.50 from
    `05_unknown_ratio/full_pace/per_domain_results.csv`;
  - **compute r 0.75/0.90 now** with the PART 8 code path and the PART 7 PO_LR logits. K2 and fusion are replay on the
    stored PO_LR trajectory; K2 never feeds back into the prompt update.
  - PART 8 gate S0 applies: S1 and S2 share one ViT trajectory.

**B2. DINOv2 for r 0.75/0.90.**
- Reuse cached DINOv2 logits by sample id. Gate: every r 0.75/0.90 sample id exists in the r 0.50 cache, with a
  manifest like PART 8's `dino_reuse_manifest.csv`.
- Infer only the missing ids, with `dino_list_infer.py`; this is a small GPU job, run it after A.

**B3. Statistics.**
- ΔH_K2 = (F+K2) − F for ViT-only, and S2 − S1 for full PACE.
- Per ratio, paired per (stream, domain), seed 1.
- Point = mean over 90 units. CI95 = cluster bootstrap over the 6 OOD streams, B 10000.
- Also report ΔACC and ΔAUROC.
- Label every r > 0.5 row "non-native (A7)". The whole of B is exploratory.

**B4. Figure `fig2b.pdf`** (vector PDF, `pdf.fonttype 42`, one column = 3.5 in wide, all text ≥ 8 pt, Okabe-Ito colours):
- x = unknown ratio r, 10-90%;
- two curves: ViT-only (F+K2 − F) and PACE full (S2 − S1);
- error bars = CI95;
- hollow markers + a light shaded band for r > 0.5 labelled "non-native";
- dashed zero line;
- legend inside, not covering data.
- Also save a PNG at 300 dpi for checking. No 3060 data anywhere in the figure.

**Outputs** in `PACE_FINAL/14_ratio_full/`: `ratio_full.csv` (ratio, system, ΔACC, ΔAUROC, ΔH, CI lo/hi, n units,
n clusters, native flag, seeds), `fig2b.pdf`, `fig2b.png`, `RATIO.md`.

`RATIO.md` must state, from the numbers:
- whether ΔH_K2 has CI lower bound > 0 at each r for each system;
- whether the K2 effect with DINOv2 is smaller than without;
- the sign at r 0.10.

## C. rho / delta sensitivity of full PACE on LAION-C (CPU replay, about 30 min)

**Precondition (fixed):** run C only if **both ON-R and ON-N passed** in A. Otherwise mark C BLOCKED and report;
running C online needs a new decision.

**C1. Grid.** One factor at a time, the other at its default:
- K2 EMA ρ ∈ {0.8, 0.9, 0.95}, with δ = 0.99;
- RunningZ δ ∈ {0.95, 0.99, 0.995}, with ρ = 0.9.

That is 5 distinct configs. Everything else is frozen.

**C2. Data and units.**
- LAION-C intensity 3, 6 OOD streams × 6 domains × seeds 1-3, stored PO_LR and DINOv2 logits.
- Per seed, macro-mean H over the 36 (stream, domain) units; then report mean ± std (ddof 1) over the 3 seeds. Also
  report ACC and AUROC.

**C3. Gate.** The default (ρ 0.9, δ 0.99) reproduces the paper's LAION-C PACE H 35.03 (mean 35.0347) to 1e-6.

**C4. Report.**
- For each factor: the best value by mean H, and whether the default is within 1 std (of the best value's seed std)
  of the best.
- **Never change the paper default based on this.**
- State that LAION-C was chosen to avoid selection on ImageNet-C.

**Outputs** in `PACE_FINAL/15_sensitivity/`: `sensitivity.csv`, `SENSITIVITY.md`.

## D. Optional: seeds 2-3 for the ratio figure (GPU, about 13 h)

**When:** run only after A and B are COMPLETE and the GPU is otherwise free. Stop after any stream-ratio cell if the
researcher needs the GPU.

**D1. Runs.**
- PO_LR (the F trajectory) at r 0.10/0.25/0.75/0.90 for seeds 2 and 3, 6 streams.
- r 0.50 seeds 2-3 already exist.
- Lists: the PART 7 / E5A builder with the seed-k order of the main runs. Gate: every list's sha256 is recorded, and
  the r 0.50 seed-k list reproduces the stored seed-k manifest.
- No A0 needed: the K2 effect only uses F and F+K2.
- DINOv2: reuse by sample id; the order changes, the images do not.

**D2.** Recompute B for seeds 1-3:
- unit = (stream, domain), seed mean;
- same bootstrap;
- write `ratio_full.csv` rows with seeds "1-3" next to the seed-1 rows;
- redraw `fig2b.pdf` from the 3-seed rows;
- keep the seed-1 figure as `fig2b_seed1.pdf`.

## E. Expected wall time (RTX 5080, GPU idle)

| Section | Device | Estimate | Basis |
|---|---|---|---|
| A1-A2 ON-R + ON-N, Textures 15 domains each | GPU | about 85 min | about 105 s PO_LR + about 61 s DINOv2 per domain (AUDIT_ICIP §3), × 30 domains |
| A3 cost, 12 runs × 1 domain | GPU | about 40 min | 105-170 s per domain + about 1 min model load |
| A4 snapshot run | GPU | about 5 min | 1 extra run |
| B (incl. possible DINOv2 for missing ids) | CPU (+ small GPU) | 20-40 min | replay as PART 8 |
| C | CPU | 20-30 min | 5 configs × 108 units replay |
| D, 48 stream runs | GPU | about 13 h | about 5.5-6.7k images per domain × 10.55 ms/image × 15 domains, about 16 min per stream run |

Total without D: **about 3 h**. With D: **about 16 h** (B and C overlap with D on the CPU).

## F. Final report

Append "PART 11 (A11)" to TIER2_REPORT.md:
- verdict of ON-R and ON-N, and whether the paper may keep replay numbers;
- the online cost table next to the summed-component table, with the differences named;
- the Fig 2(b) statements from RATIO.md;
- the sensitivity sentence from SENSITIVITY.md;
- what is still single-seed.
