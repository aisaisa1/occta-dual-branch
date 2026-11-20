# PROTOCOL SM10: detection-gated adaptation set for the classification path (frozen 2026-11-20, before any SM10 run)

## Motivation (diagnostic D21, CPU, correlational)
At an equal per-batch admission count, the detection path's energy (PO_LR_ALL) selects a cleaner adaptation set than
the classification path's own native routing. Purity rises 0.699→0.802 (Places365), 0.709→0.815 (Textures),
0.827→0.949 (iNaturalist), 0.704→0.894 (SUN), 0.582→0.602 (SSB-Hard) and 0.706→0.750 (NINCO), winning 15/15 domains
(SSB-Hard 14/15). ID recall rises by the same amount. Compute-matched control C1 showed that VRDD's classification
path does not beat a DOCO ensemble on ACC; SM10 tests whether coupling the two paths fixes that.

## Arm `PO_LR_EG` (harness `run_sm10.py` = `run_sm8.py` + this arm; run_sm8 unchanged)
- Identical to `PO_LR`: persistent AdamW, lr × 6.5 on refine steps, native bootstrap, same loss and β.
- **Admission on refine steps:** native routing runs once, exactly as before (FIFO append + KMeans), giving its count
  n_b. The admitted set is then the top-n_b samples of the batch by energy (logsumexp) of the detection path
  `PO_LR_ALL` of the **same seed and tag**, read from that run's `outputs.npz`. Those are pre-update logits of the same
  batch, so the gate is causal; the detection path does not depend on the classification path. The run refuses if
  the detection run is incomplete, its hash differs, or its sample order differs.
- Bootstrap (stream batch 0, no adapted prompt yet): native admission, so the batch-0 parity gate is unchanged.
- Prediction: `PO_LR_EG` logits. VRDD-EG = `PO_LR_EG` prediction + `PO_LR_ALL` energy score. The detection path is
  unchanged by SM10.

## Machine
Run on the 5080 once its A2 gates pass (Sanity, Stage B, Main), paired with the 5080's own `PO_LR` / `PO_LR_ALL`
runs of the same seed. Fallback: the 3060 after pipeline15, paired with the 3060 runs. The two machines are never mixed.

## Screen (Places365, seed 1, 15 domains): decision rule (frozen)
Against `PO_LR` seed 1 on the same machine, own-path ACC (mean of 15 domains):
- **PASS** if ΔACC ≥ +0.30 **and** ACC is higher in ≥ 9/15 domains.
- Reported, not gated: AUROC and H of VRDD-EG vs VRDD-K1; actual purity and ID recall of the admitted set (labels used
  for evaluation only); `eg_overlap` with the native mask.
- Otherwise REJECT. It is reported as a negative result and VRDD stays as is.

## Confirmation (only after PASS)
1. Places365 seeds 2 and 3. PASS if the 3-seed mean ΔACC ≥ +0.30.
2. Held-out streams (Textures, iNaturalist, SUN, SSB-Hard, NINCO), seeds 1–3. Confirmed if ΔACC > 0 on ≥ 4/5 streams
   (3-seed mean) **and** VRDD-EG H ≥ VRDD-K1 H on ≥ 4/5 streams.
3. If confirmed, `PO_LR_EG` replaces `PO_LR` as VRDD's classification path (declared amendment). The C1
   compute-matched comparison is repeated with VRDD-EG.

No hyperparameter is introduced; n_b is the native count. The only change is which samples are admitted.
