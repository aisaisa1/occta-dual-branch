# PART 8 (RTX 5080): E5A unknown-proportion sensitivity with full PACE (ViT + K2 + DINOv2-L)

Depends on PART 7 (r 0.75 / 0.90 PO_LR runs + amendment A7). Run PART 8 after PART 7 is COMPLETE; r 0.10 / 0.25 / 0.50 can
start immediately.

## 1. Objective
The existing E5A (TIER2_REPORT.md, `05_unknown_ratio/e5a_summary.csv`) is ViT-only: DOCO, F, F+K2 all-target, F+K2
routed-known. PART 8 asks whether K2 still adds value when the frozen DINOv2-L/14 branch is fused, across unknown
proportions:

  Does K2 (online affine moment alignment of the CLS features reconstructed from the ViT logits; C1: not "embedding
  calibration") improve open-set classification and OOD detection at every unknown proportion once DINOv2 is fused?

This complements, and never replaces, the ViT-only E5A rows.

## 2. Configurations (exactly the frozen E2 cells)
| ID | Cell | ViT trajectory | K2 | DINOv2 | Class | Score |
|---|---|---|---|---|---|---|
| S1 | A101 F+DINOv2 | PO_LR (F) | off | on | (logsm V + logsm D)/2 | Z(lse V) + Z(lse D) |
| S2 | A111 PACE | PO_LR (F) | on (all target, rho 0.9) | on | (logsm K2(V) + logsm D)/2 | Z(lse K2(V)) + Z(lse D) |

V = PO_LR logits, D = DINOv2-L lc logits, Z = RunningZ (EMA 0.99, past batches), as `frozen_config.yaml` `fusion`.

**Key fact, verify it, do not assume it:** K2 is applied to the stored PO_LR logits after the fact and never feeds back into
the prompt update. S1 and S2 therefore share ONE ViT trajectory (the same `outputs.npz`), so the trajectory is identical by
construction. Gate S0 (below) proves this from the code path and the files. If S1 and S2 would need different PO_LR runs,
stop: that is a design error to report, not a result to interpret.

Consequence: PART 8 needs **no new ViT GPU run**. ViT logits come from:
- r 0.50: the main runs (seed 1);
- r 0.10 / 0.25: `05_unknown_ratio/work_r010`, `work_r025` (tier 2);
- r 0.75 / 0.90: PART 7 outputs.
Only DINOv2 logits on the new lists are missing (TIER2_REPORT: "No DINO logits exist for the new lists").

## 3. Populations (read the existing lists, do not rebuild them)
| r | known kept | unknown kept | batches | definition |
|---|---:|---:|---:|---|
| 0.10 | 4952 | 552 | 86 | native, `LISTS_MANIFEST.json` r010 |
| 0.25 | 4992 | 1664 | 104 | native, r025 |
| 0.50 | 4992 | 4992 | 156 | native, main runs (`p1_samples`) |
| 0.75 | about 1664 | about 4992 | 104 | non-native (A7, known reduced, unknown 5000) |
| 0.90 | about 552 | about 4952 | 86 | non-native (A7) |

Counts are after drop_last. Copy the r 0.75 / 0.90 counts from PART 7's manifest; do not take them from this table.
Every list is a subset of the r 0.50 sample set (or of its full listing, for the few samples dropped by drop_last at r 0.50).
Population validation = the existing G1–G5 results. Re-check each list's sha256 against the manifest; never regenerate a list.

## 4. DINOv2 logits on the E5A lists (CPU-first, GPU only for what is missing)
DINOv2 is frozen and eval-mode with a linear head: each sample's logits do not depend on its batch or its order.
1. **Reuse (CPU):** for each (r, stream, domain), map every list path to the existing r 0.50 DINO file
   (`$DB0_OUT/dinov2_l14_lc/<stream>/<NN_domain>.npz`, same model, transform and checkpoint sha256). Gather the logits in
   the E5A list order. Labels must match exactly.
2. **Missing samples:** these are paths absent from the r 0.50 file (expected only the drop_last remainders, "filled from
   listing"). Run `dino_list_infer.py` on those paths only, on the GPU, written to a NEW root
   `05_unknown_ratio/dino_e5/<rk>/<stream>/`. Never overwrite an existing DINO file.
3. **Gate D1:** on one domain per stream, re-infer 256 reused samples. Argmax agreement must be >= 0.999 (the stage0 rule)
   and max |logit diff| must be logged.
4. Model: `dinov2_vitl14_lc`, local hub cache only, Resize 256 bicubic, CenterCrop 224, ImageNet mean/std. Record the
   sha256 in `experiment_config.yaml`. No download.

## 5. Gates before any number is read
- **S0:** S1 and S2 read the same PO_LR `outputs.npz` and the same DINO array. Their predictions differ only through K2.
  - Check in code (one function, K2 flag the only difference).
  - Check on data: with K2 replaced by the identity, S2 must reproduce S1 bit-for-bit on one domain.
- **S1-parity:** the r 0.50 S1 / S2 seed-1 means must reproduce E2 A101 / A111 seed 1 exactly. A111 seed 1 = 77.57; take
  A101 seed 1 from `factorial_ablation` / per-seed CSVs.
- **S2-parity:** the ViT-only rows recomputed by the new evaluator must equal the existing `e5a_summary.csv` bitwise.
  If they do not, stop and report.
- **Disk check:** free space >= 1.5 x need. **GPU:** only for the missing-sample DINO inference, queued behind any
  running job of ours. One GPU job of ours at a time; never interrupt another job.
- Commit `experiment_config.yaml` (amendment A8: "PART 8, researcher decision 2026-11-29, before any number; S1/S2 =
  A101/A111 on the E5A lists; exploratory seed 1") before the first DINO run.

## 6. Metrics and statistics
- Per configuration and ratio, report ACC, AUROC, H, routed precision and known recall. Also ΔH(r) = H(S2) − H(S1) and
  ΔAUROC(r). ΔACC is reported too; it is expected to be small because K2 also moves the class logits.
- **Uncertainty:**
  - Use the same cluster bootstrap over the 6 OOD streams (B 10000) as the existing E5A and Table V. This is a CI over
    streams, not over seeds, and it keeps the new rows comparable with the ViT-only ones.
  - Label every row "exploratory, seed 1".
  - No p-value-based claim and no Holm family.
- **Cost:**
  - Do not re-time anything. S1 and S2 cost the same GPU time: K2 runs on the CPU, < 1 s per domain.
  - Report per ratio the B0 idle-GPU cost scaled to N, i.e. PO_LR s/domain + DINO s/domain from `branch_efficiency.csv`
    x N_r / 9984, plus the measured K2 CPU time.
  - Report peak VRAM from B0 (14.50 GiB with branches parallel, 9.17 GiB with branches sequential).
  - Mark all cost numbers "scaled from B0". New timing is only valid on an idle GPU.
- r = 0 (closed set, Part 1 IN-C): add S1 / S2 ACC only (AUROC / H N/A), if the closed-set DINO logits and PO_LR runs are
  on the same list. Otherwise write "not available".

## 7. Outputs (new directory; previous E5A outputs untouched)
- Code: `research_integration/port_5080/pace_final/e5a_full_pace.py`, a new file that imports K2, RunningZ and the
  fusion code from the modules used by E2 (no copy-paste reimplementation).
- Committed results: `research_integration/port_5080/PACE_FINAL/05_unknown_ratio/full_pace/`, containing
  - `experiment_config.yaml`
  - `population_manifest.csv`
  - `sample_id_validation.csv`
  - `dino_reuse_manifest.csv` (per domain: n reused, n newly inferred, D1 agreement)
  - `per_domain_results.csv`
  - `e5a_full_pace_summary.csv`
  - `runtime_memory_summary.csv`
  - `validation_report.md`
  - `reproducibility_manifest.md` (commit hash, list sha256, DINO sha256, commands, logs)
- Large arrays (DINO npz) stay under `$VRDD_5080_ROOT`. Commit no npz/pt.

Comparison table (append to TIER2_REPORT.md as "E5A full PACE (A8)"):

| r | F+DINO ACC | F+DINO AUROC | F+DINO H | PACE ACC | PACE AUROC | PACE H | ΔH [CI95] | ΔH ViT-only (F+K2 − F) [CI95] |
|---|---|---|---|---|---|---|---|---|

The last column is copied from the existing `e5a_summary.csv`, so both K2 effects appear side by side. Never average or merge
the two.

Figure: ΔH(r) for the dual-encoder setting and for ViT-only, two lines on one axis (both are ΔH, same unit). Use filled
markers for r <= 0.5 and hollow markers for non-native r > 0.5. ΔAUROC goes in a supplementary panel.

## 8. Final analysis (answer from the numbers; no predetermined conclusion)
1. Does K2 improve H at each r (sign and CI over streams)?
2. Is ΔH(r) monotone in r?
3. Does it differ from the ViT-only ΔH(r)? Note that the factorial already shows a K2xD interaction of −0.28 H on IN-C at
   r 0.5, so a smaller ΔH with DINOv2 is expected.
4. Does DINOv2 change the size of K2's contribution, and is that due to AUROC or to ACC?
5. Does a high r degrade ACC? Answer separately for r <= 0.5 and r > 0.5: the known set is smaller and different at
   r > 0.5, so ACC across that boundary is not like-for-like.
6. How does the non-native construction at r > 0.5 limit the interpretation?
7. Are more seeds needed? Recommend, but do not run, seeds 2–3; that is tier 3 and needs a new decision.

## 9. Fixed rules
- 5080 numbers only. Never mix ViT-only and dual-encoder rows in one cell. Never substitute 3060 values.
- Labels are used only for evaluation. No downloads. No deletion; failed runs go to `failures/`. /mnt/data_recovery is
  read-only.
- Commit to setup-5080. Text files must be LF (`grep -c $'\r'`). End commit messages with
  `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`
- Continue automatically after each stage report. Stop only on HARD FAIL, BLOCKED (that ratio/stream only) or a decision
  outside this prompt.
