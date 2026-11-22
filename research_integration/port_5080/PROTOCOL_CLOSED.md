# PROTOCOL_CLOSED: closed-set CTTA, DOCO vs VRDD-1x on ImageNet-C (DRAFT 2026-11-21; frozen only on user approval)

## Question
Does VRDD's optimizer memory (persistent AdamW, lr x 6.5: arm PO_LR = VRDD-1x) still help when there are no unknowns?
Note: VRDD's *branch separation* (classification path vs detection path PO_LR_ALL with energy) has no object in a closed
set (no detection task), so it cannot be tested here. What closed-set can test: the optimizer component, and the cost of
DOCO's routing when every sample is known (routing then only discards useful samples).

## Native reference (repo DOCO, unchanged)
`closed_imgnetCLASR.sh` -> `octta_closed_main.py` -> `octta_data.load_imagenetc_with_ood` with NUM_OOD_SAMPLES 0:
ImageNet-C severity 5, 15 corruptions in the cfg order, continual (reset only before the first corruption), NUM_EX 5000 =
first 5000 entries of robustbench `imagenet_test_image_ids.txt` (997 classes, the same ID images as the OCTTA benchmark),
DataLoader shuffle=True / generator seed 1 / drop_last=True -> 78 batches x 64 = 4992 samples per domain, batch 64,
RNG_SEED 1, DOCO hyper-parameters of `ood_doco.yaml` and the OCTTA runtime (beta 0.5, 8 prompts, EMA 0.999, pool 512).
Metric: ACC on known samples (`octta_metrics.get_metrics`; AUROC is defined as 0.0 there when no unknown exists and is
not reported). Report mean ACC over the 15 domains (and error = 100 - ACC).

## Harness (copies only; no upstream change)
- `closed_lists.py`: replicates the native order; `verify` calls the native loader itself (no image opened).
  3060 (torch 2.0.1): native order equal on gaussian_noise and jpeg_compression (order sha256 682f9ab0...).
- `build_p1_closed.py`: DOCO+P1 cache via the archived runtime `run_stream` (same path as the OCTTA P1 cache), replay of
  the closed lists, count gates 4992 / 0 / 78 batches, ACC-only metric parity, NUM_OOD 0. Static CPU check passed.
- `closed_source.py`: native `source` method, P1 transform, pinned checkpoint, same replay order (inference only).
- VRDD arms run with the frozen `run_sm8` harness through `run_sm_linux.py`, with VRDD_P1_ROOT = closed cache and a
  separate VRDD_WORK_ROOT (storage key "places365" is a directory name only; no OOD file is opened).

## Arms (2 x 2 + source), ImageNet-C closed, seeds 1-3
| | native routing | admit all (_ALL) |
|---|---|---|
| native optimizer (re-created each batch) | A0 = DOCO+P1 (seed 1: the closed P1 cache) | A0_ALL |
| persistent AdamW lr x 6.5 | **PO_LR = VRDD-1x** | PO_LR_ALL |
Plus Source (no adaptation). Seeds 2-3 use the harness trajectory replicate (prompt initialisation only), as in OCTTA.

## Gates (fixed before any run)
1. Order: `closed_lists verify` on the 5080 must report native_order_equal true (its torch may differ from the 3060).
2. Smoke: `build_p1_closed --smoke-domains 1` completes; harness A0 seed 1 domain 0 reproduces the cache logits bitwise
   (existing run_sm8 A0 parity gate). Any failure stops the line.
3. Sanity: DOCO (A0) mean ACC > Source mean ACC.
## Hypotheses and decision (fixed before any run)
- **H1 (primary):** PO_LR - A0 mean ACC >= +0.5 over seeds 1-3, positive in >= 2/3 seeds and in >= 9/15 domains (seed
  mean). Reference effect in OCTTA ImageNet-C (3060, 3 seeds): +1.18.
- H2 (information): A0_ALL - A0 = cost of routing in closed set. H3 (information): (PO_LR_ALL - A0_ALL) vs (PO_LR - A0),
  whether the optimizer effect depends on admission.
- If H1 fails: VRDD's optimizer gain is open-set-specific (interacts with routing / unknown contamination); reported as such.
- Not mixed with 3060 numbers in any paired table.

## Cost estimate (5080)
About 1 min per domain per adapting arm (E3/XD: about 2 min per 9,984-sample domain; closed domains have 4,992 samples):
about 15 min per arm-stream. Seed 1: P1-closed build (= DOCO) 15 min + A0_ALL, PO_LR, PO_LR_ALL 45 min + Source 3 min
= about 65 min. Seeds 2-3: 4 arms each, about 2 h. Total about 3 h plus about 10 min of gates. Peak VRAM (3060 runs on
9,984-sample domains): PO_LR 6.2 GiB, _ALL arms 7.5 GiB; the 5080 has 16 GB.

## Amendment C1 (2026-11-21, after the closed P1 build, before any adapting arm ran)
Observed on the 5080: P1-closed build COMPLETE (15 domains x 4992 known, 0 unknown, 550 s; DOCO+P1 closed mean ACC 64.93;
domain 00 of the full build identical to the smoke in ACC and logits sha256). The harness A0 check (seed 1, domain 0) was
BLOCKED by `config identity differs from P1 INITIAL_STATE`: the SM process loaded the native config with
NUM_OOD_SAMPLES 5000, while the closed cache was built with 0. A second latent failure was found in the code before it
could occur: geo_lib.domain_metrics computes an entropy AUROC that raises without unknowns.
Fix (wrapper only, frozen files untouched): `run_sm_closed.py` applies the identical build_p1_closed.patch_runtime in the
harness process and a closed domain_metrics (auc = 0.0 as the native evaluator, h = 0, fa_u = NaN; ACC, fr_s, admitted,
purity unchanged); `run_stream_closed.sh` = run_stream_linux.sh calling the wrapper, logs prefixed `closed_`.
The A0 seed-1 parity gate (bitwise vs the closed cache) is unchanged and must pass before any other arm. The incomplete
directory of the blocked check is moved to `_blocked/`, never deleted.

## Amendment C2 (2026-11-22, after the 5080 stop at seed 1 A0_ALL batch 0, before any A0_ALL / PO_LR / PO_LR_ALL outcome)
Observed: closed_s123.sh stopped with `A0_ALL P1 parity batch 0: logits False, mask False`. Cause (harness bug, not the method):
run_sm8.py held every seed-1 arm whose update rule is A0 to bitwise A0 parity on every batch, including A0_ALL, which admits
every sample by design and therefore cannot equal native A0. The 3060 A0_ALL seed-1 run predates run_sm8 (older harness), so
this path had never executed. Fix: the seed-1 parity gate now applies only to arms without the `_ALL` suffix (A0 / A0X every
batch; other non-_ALL arms batch 0). Every other gate (bootstrap 50 calls, refine 1 call, A0 parity) is unchanged; no arm,
metric, threshold or H1 rule changes. The partial A0_ALL domain-0 directory is moved to `_blocked` (not deleted) and the chain
resumes (A0 seed 1 domain 0 and Source are already COMPLETE and skipped).

## Amendment C2a (2026-11-22, after the second stop at seed 1 A0_ALL domain 0, before any A0_ALL outcome was used)
Second instance of the same bug: the end-of-domain gate `A0 boundary/metrics parity` (prompt, adapted prompt stats, FIFO vs the
P1 A0 boundary) was also applied to A0_ALL (upd A0). C2 fixed only the per-batch gate; I missed this second check. Fix: the
boundary/metrics parity gate now also skips `_ALL` arms. Searched run_sm8.py for every other `upd in ("A0", "A0X")` gate: none
left. The batch-level, bootstrap and refine-call gates are unchanged; no arm, metric or H1 rule changes. On the 5080 overlay,
runs/_blocked is a symlink to the read-only SSD, so blocked partial directories go to runs/_blocked_rw (local disk).
