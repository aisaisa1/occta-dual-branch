# PART 11 A (A11): PACE online vs replay — verdict: **ON-R FAILS → PART 11 STOPPED (§E)**

RTX 5080, ImageNet-C sev 5, stream Textures, seed 1, 15 domains continual, run 2026-12-08 (tag `p11_online`).
Pre-registration: `PREREG_ONLINE.md` (copy in this folder, §6 / §6b), amendment A11 (`../experiment_config.yaml`, `ef278ab`).
Code: `research_integration/port_5080/online/pace_online.py` (online pipeline), `online_compare.py` (comparison; the
reading of the §6 criteria is written in its docstring and was fixed before any online number was seen),
`g1_batch_diag.py` (DINOv2 batch-size check). Per-domain numbers: `online_vs_replay_per_domain.csv`; summary:
`online_verdict.json`; `g1_batch_diag.json`.

## Decision (§E / PREREG §6b)

**ON-R fails**, so by the decision table **the whole of PART 11 stops**: A3 (cost), A4 (tensors), B (Fig 2(b)) and C
(ρ/δ sensitivity) were **not run**. ON-N also fails (argmax agreement 96.54 % < 99.9 %). Nothing below changes a threshold.

There are two independent sources of difference. They first appear as follows.

| Source | First appearance | Size | Caused by the online pipeline? |
|---|---|---|---|
| **DINOv2** (batch 64 online vs batch 128 cache) | domain 00, batch 0 | fp32 \|Δ\| ≤ 2.1e-5; after fp16, 534,151 of 149.76 M elements differ, 43,171 by > 1 ulp (max 109 ulp, all on elements with \|x\| < 1; on \|x\| ≥ 1 never > 1 ulp) | yes, by design (batch 64 is the online shape) |
| **ViT routing (DOCO admission)** | domain 10 (brightness), batch 2 | 1 sample of 64 flips its KMeans admission; the prompt update then differs and the PO_LR trajectory diverges for domains 10-14 (max \|ΔK1\| 8.56 logits, fused argmax down to 81.6 %) | **no**: the plain frozen harness reproduces the online run |

### DINOv2 (G1)

- `g1_batch_diag.json` (domain 00, first 256 samples, same model, transform, TF32 off):
  - batch 128 in-process → **bitwise equal** to the cache in fp16, with or without `use_deterministic_algorithms`;
  - batch 64 → 967 fp16 elements differ; batch 64 vs batch 128 in fp32: max |Δ| 2.1e-5.
  - So the DINOv2 difference is the batch size alone (cuBLAS shape), as PREREG §1.2 expected.
- The approved exception allows ≤ 1 fp16 ulp. Measured in ulps of each element, near-zero logits differ by up to 109 ulp
  (the absolute difference stays ~1e-5). Read literally, the exception's precondition is not met, so ON-R is judged
  on the strict criteria. For domains 00-09 (before the ViT divergence) the metrics would have met the exception's
  metric part: |ΔACC|, |ΔAUROC|, |ΔH| ≤ 0.0000 pp, fused argmax ≥ 99.99 % (minimum 99.990 % at 09_fog), max |ΔS| 5.3e-3.

### ViT trajectory (G0 extended to all domains)

- **G0 (domain 00): PASS.** Online PO_LR logits after fp16 are bitwise equal to the stored `outputs.npz`. They stay
  bitwise equal for domains 00-09; ON-R K2 logits differ by ≤ 7.1e-15 there.
- The domain-09 boundary state and PO state written by the online run are byte-identical to the stored ones
  (`boundary_sha256` a1fa13ad…, `po_state_sha256` 316100e4…), yet domain 10 differs from batch 2 on.
- Diagnostics (all from the stored domain-09 boundary of `main`, tag dirs `p11_diag_*`):
  - plain frozen harness (`run_sm_linux`, **no online wrapper**) → bitwise equal to the **online** run, 9,823/9,984 rows
    different from the stored run, first at batch 2;
  - same with `OMP_NUM_THREADS=1` (batches 0-3) → again equal to the online run, not to the stored one.
- In batch 2, every routed (ID) row is identical; the admission mask differs in exactly one sample
  (33 vs 34 admitted). DOCO's admission is `sklearn KMeans(n_clusters=2, random_state=0, n_init=10)` on the pooled OOD
  scores (`imagenet/method/doco.py:115`), so this is a near-tie that flips.
- **Conclusion:** the stored Textures seed-1 PO_LR trajectory (run 2026-11-23, images read from `/mnt/data_recovery`)
  is not reproducible bitwise on this machine today from domain 10 on. Today's environment is self-consistent: two
  runs agree, and the thread count makes no difference. Not determined: whether the cause is a library/runtime
  change since 2026-11-23 or bytes of an image file. The data disk is now mounted at `/media/aisya/Data`, and
  `/mnt/data_recovery` is empty, so the original files could not be compared.
- K2, DINOv2 fusion and RunningZ are not the source: they reproduce the replay to ≤ 7e-15 wherever their inputs are equal.

## Gates

| Gate | Result |
|---|---|
| G0 ViT parity, domain 00 | PASS (bitwise) |
| G1 DINOv2 b64 vs cache b128, domain 00 | max \|Δ\| (online fp32 vs cache fp16) 0.0078 = fp16 rounding of the cache; 36,788 fp16 elements differ; batch-size effect only (see above) |
| G2 no NaN/Inf, 9,984 samples, labels and sample-id hash per domain | PASS, all 15 domains |
| Replay parity: replay recomputed here == `01_main` M5 Textures seed 1 per domain | PASS (max \|Δ\| 0.0 pp) |
| Head = K2's W, b (bitwise); feature found for every logit row; K2-on-features == K2 on W⁺(z−b) | PASS |

## Comparison (Textures seed 1, PACE full = F+K2+DINOv2)

| | domains 00-09 ON-R | domains 00-09 ON-N | domains 10-14 ON-R | domains 10-14 ON-N |
|---|---|---|---|---|
| max \|ΔK1\| (ViT+K2 logits) | 7.1e-15 | 3.5e-3 | 8.56 | 8.56 |
| max \|ΔS\| | 5.3e-3 | 7.2e-3 | 2.60 | 2.60 |
| min fused argmax agreement | 99.990 % | 99.930 % | 81.62 % | 81.64 % |
| max \|ΔACC\| / \|ΔAUROC\| / \|ΔH\| (pp) | 0.0000 / 0.0000 / 0.0000 | 0.020 / 0.001 / 0.013 | 0.240 / 0.176 / 0.098 | 0.260 / 0.176 / 0.111 |

Stream means (15 domains): H replay 78.099, ON-R 78.091, ON-N 78.089; ACC 70.438 / 70.422 / 70.418;
AUROC 87.888 / 87.896 / 87.896. ON-N stream-mean differences are −0.020 / +0.008 / −0.010 pp (ACC / AUROC / H), and
the largest per-domain |ΔH| is 0.111 pp (12_elastic_transform), so these two ON-N criteria would pass. The argmax
criterion (≥ 99.9 %) fails, because of the ViT divergence in domains 10-14.

## What this means for the paper's replay numbers (one paragraph)

Where the ViT trajectory is the same (domains 00-09), replaying K2, DINOv2 and RunningZ on the stored fp16 logits
reproduces the online computation to ≤ 7e-15 on the ViT side and to the batch-size noise of DINOv2 (≤ 2e-5 in fp32). The
metrics are unchanged (ON-R) or change by ≤ 0.02 pp (ON-N, no fp16 rounding). So the replay itself is not a source of
error. The check could not pass as pre-registered, for two reasons:
- the approved ≤ 1-ulp exception does not cover the batch-64 DINOv2 differences on near-zero logits;
- the stored ViT trajectory no longer reproduces bitwise from domain 10 on.

The second is a reproducibility finding about the stored PO_LR runs (one KMeans admission near-tie), not about online
vs replay. Its effect on this stream's PACE means is ≤ 0.02 pp (H 78.099 → 78.091). Whether the paper may keep the
replay numbers, and whether to rerun or accept this, is the researcher's decision. Per §E, PART 11 stops here and the
summed-component cost table is not replaced (A3 not run).

## Closure (researcher decision 2026-12-08, amendment `amendment_A11_closure_2026_12_08` in `../experiment_config.yaml`)

1. The ON-R **FAIL stands literally**. Its sources are (a) the DINOv2 batch 64 vs 128 numerical difference (max 2.1e-5
   fp32) and (b) the stored PO_LR trajectory, which is not bitwise reproducible from domain 10 on because of one K-Means
   admission flip.
2. Evidence that the replay is correct: domains 00-09 metric differences 0.0000 pp; 15-domain stream-mean H replay
   78.099 vs ON-R 78.091 vs ON-N 78.089 (≤ 0.01 pp).
3. **Sentence allowed in the paper:** the replay matches the online evaluation within 0.01 H-score points on the tested
   stream (Textures, seed 1, stream mean; per-domain |ΔH| reaches 0.11 pp).
4. No trajectory rerun; the ≤ 0.02 pp effect is accepted. A3, A4, B and C are not run. **PART 11 is closed.**

## A3 / A4 online cost (researcher decision 2026-12-08, `amendment_A11_cost_2026_12_08`, committed `8e474d2` before measuring)

Run outside §E. One process per run, with the ViT (frozen harness) and DINOv2-L both on the GPU; DINOv2 runs online on
the same 64 images, with no cache. Setup:
- Textures domain 01 (shot_noise), 156 batches of 64.
- Each run starts from the domain-00 boundary of its own trajectory:
  - PO_LR: the stored `main` run;
  - A0: fresh run `p11_a0src`, bitwise gated against the P1 cache on every batch and on the boundary.
- Batch 0 is warm-up and is not counted. 3 repeats, configs rotated by the first 3 rows of a 4×4 Latin square, fresh
  process each time, GPU idle before each run.
- Before each config: `torch.cuda.empty_cache()`, `reset_peak_memory_stats()`, `synchronize()`.
- Peak memory is read per batch, with a reset after each read; the reported peak is the max over batches 1-155.
- Code: `online/pace_online.py --cost`, `online/p11_cost_chain.sh`. Every run is a row in `cost_online.csv`, plus
  mean / std rows and one diagnostic row.

| config | peak **allocated** GiB | peak reserved GiB | GPU compute s (b1-155) | ms/img (GPU) | wall s/domain (harness, incl. image loading) |
|---|---|---|---|---|---|
| DOCO+P1 (A0) | **3.687 ± 0.000** | 4.570 ± 0.000 | 65.7 ± 0.6 | 6.62 ± 0.06 | 109.3 ± 28.0 |
| PACE ViT-only (PO_LR + K2) | **3.688 ± 0.000** | 4.531 ± 0.000 | 67.9 ± 0.8 | 6.84 ± 0.08 | 410.7 ± 36.6 (see note: 118.0 with 1 BLAS thread) |
| DOCO+DINOv2 (A0 + DINOv2 + LOGP/RunningZ) | **4.840 ± 0.000** | 5.574 ± 0.000 | 128.3 ± 0.2 | 12.93 ± 0.02 | 197.3 ± 13.0 |
| PACE full (PO_LR + K2 + DINOv2 + fusion) | **4.840 ± 0.000** | 5.922 ± 0.000 | 130.9 ± 0.5 | 13.20 ± 0.05 | 188.9 ± 6.2 |

Mean ± std (ddof 1) over the 3 repeats. Memory is exactly repeatable (std 0); in MiB the allocated peaks are 3775.4 /
3776.5 / 4956.5 / 4956.2.

**Next to the paper's summed-component table** (`TABLES_PART2_5080.json` → `efficiency`):

| system | paper VRAM (reserved, max over runs; parallel = sum) | online peak reserved / allocated | paper s/domain (sum of components) | online wall s/domain |
|---|---|---|---|---|
| DOCO+P1 | 7.35 | 4.57 / 3.69 | 103.9 | 109.3 |
| PACE ViT-only | 9.17 | 4.53 / 3.69 | 105.5 | 410.7 (118.0 with 1 BLAS thread) |
| DOCO+DINOv2 | 12.69 parallel / 7.35 sequential | 5.57 / 4.84 | 165.6 | 197.3 |
| PACE full | 14.50 parallel / 9.17 sequential | 5.92 / 4.84 | 167.2 | 188.9 |

The differences have three sources:
1. The paper's VRAM is the **maximum `max_memory_reserved` over 254 / 378 runs** (all streams, seeds, benchmarks).
   Here it is one domain, read in one process.
2. The paper's "parallel" value **sums** two peaks measured in separate processes. Online, the ViT and DINOv2 share
   one process and one caching allocator. DINOv2 adds 1,181 MiB allocated, which is exactly its weight footprint (pre-batch baseline 1878.4 vs 697.3 MiB; peak
   4956.5 vs 3775.4 MiB). Its inference activations do not raise the peak, which stays in the ViT adaptation backward.
3. The paper's DINOv2 time was measured offline at batch 128 with 8 DataLoader workers. Online, the 64 images are
   decoded a second time on the main thread for the DINOv2 transform, which adds wall time outside the GPU (wall 189-197 s
   vs GPU 128-131 s).

**Wall time of PACE ViT-only:**
- The 410.7 s is CPU contention, not GPU cost. Its GPU compute is 67.9 s, against 65.7 s for DOCO+P1.
- A diagnostic run with `OPENBLAS_NUM_THREADS=1` (not one of the 3 repeats) gives a 118.0 s wall, with the same
  67.8 s GPU, the same peak and the same ACC.
- Cause: the K2 float64 matmul (`(x − μ)/σ · σ_s + μ_s` then `@ W.T`, `pace_online.py:k2_on_features`) runs on
  OpenBLAS with 24 threads, which then compete with the harness's single-threaded image decoding between batches.
- In PACE full, the DINOv2 forward and second decode sit between these calls, and the slowdown does not appear there
  (188.9 s). For a fair cost figure, K2 should run with 1 BLAS thread or on the GPU.
- The wall times of all configs also include image decoding from the ntfs-3g data disk. Its spread (A0: 89.6 to
  140.0 s) is disk / page-cache noise, so **GPU compute is the stable time metric**.

**A4, accumulated tensors:** `memory_allocated()` after every batch grows by **0.00 MiB** from batch 1 to batch 155 in all
12 runs (threshold 64 MiB). Nothing accumulates, so no `memory_snapshot()` run was needed and nothing was changed.

### Where the PACE ViT-only vs DOCO+P1 memory difference comes from

Measured in the same domain and process setup, **the difference is +1.09 MiB allocated (3776.5 vs 3775.4 MiB, +0.03 %),
and −39 MiB reserved.** F and K2 do not add a meaningful tensor:

1. **PersistentAdamW state** (`strong_method/run_sm8.py:65-83`):
   - `exp_avg` and `exp_avg_sq` of `model.model.prompts` ([8, 768] fp32, 6,144 elements, 24 KiB each) plus `step`;
   - loaded from `po_state.pt` at `run_sm8.py:292-293`;
   - measured in the pre-batch baseline: +49,664 B = 2 × 24,576 B + `step` + 512-B allocator rounding (697.356 vs
     697.309 MiB);
   - during each refine step, `PersistentAdamW.build` clones the state into the new AdamW (`run_sm8.py:75`), and
     `harvest` clones it back after the step (`run_sm8.py:83`). That is at most about another 48 KiB at a time. DOCO's
     native AdamW (A0) creates the same two buffers at its own `step`, so only the carried copy is extra.
2. **K2 online** (`online/pace_online.py:102-103`, `head_hook`; `:105-119`, `features_for`):
   - the hook on `vit.head` keeps references to the head input / output of each head call of the batch
     (≤ 64 × 768 and 64 × 1000 fp32 per call; `.detach().float()` on fp32 is an alias, so no copy), until the K2 step
     reads the matching rows;
   - `features_for` builds a [64, m, 1000] bool comparison (≤ 4 MiB transient, after the backward);
   - K2 itself runs on the CPU (float64 numpy), so it uses no GPU memory.
3. **What actually sets the peak** for both configs is the number of samples DOCO admits for adaptation in the batch:
   - `forward_and_adapt` (`imagenet/method/doco.py:409-431`) runs `model.forward_features(x)` with autograd on the
     admitted samples (`:410`) and keeps the activations until `loss.backward()` (`:430`);
   - a per-batch fit gives peak ≈ 796 MiB + 78.4 MiB × n_admitted, for A0 and for PO_LR alike (slopes 78.41 vs 78.45);
   - both runs peak at a batch with n_admitted = 38 (A0 batch 32, PO_LR batch 67);
   - between batches with the same n_admitted, the peak varies by −5.8 to +11.3 MiB, from batch content and the
     size of the OOD inference forward. So the 1.09 MiB cannot be split exactly between items 1-2 and the different
     trajectory; it lies inside that spread.
4. **Reserved is lower for PACE ViT-only** (4.531 vs 4.570 GiB). This is caching-allocator history (block sizes that
   follow the varying admitted counts), not a tensor of F.

**Consequence for the paper's 9.17 vs 7.35 GiB:**
- That difference is not a tensor of F. It comes from comparing `max_memory_reserved` maxima over different run sets.
- In the IN-C runs that I could scan (182 A0 and 270 PO_LR runs), the largest reserved peak is 7.350 GiB for A0 and
  8.654 GiB for PO_LR. Both peaks occur in a run whose largest batch admitted 47 samples (ssb_hard, jpeg_compression).
- So at the same admission count, reserved differs by 1.3 GiB between runs. Reserved follows the allocator's history,
  while allocated follows n_admitted (correlation of max n_admitted with peak reserved: 0.69-0.70).
- The paper should report `max_memory_allocated` (here 3.69 GiB for both) or say that F adds about 49 KiB of optimizer
  state.
