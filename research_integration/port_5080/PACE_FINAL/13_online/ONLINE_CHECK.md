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
