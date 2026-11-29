# E5A full PACE (amendment A8): validation report

RTX 5080, IN-C, seed 1, exploratory. S1 = A101 F+DINOv2, S2 = A111 PACE (F+K2+DINOv2). Both read the same PO_LR
`outputs.npz` and the same DINOv2-L logits; K2 is the only difference. All gates were evaluated before any number was read
(`gates.json`); the evaluator raises HARD FAIL if any gate fails.

| gate | result | detail |
|---|---|---|
| list integrity | PASS | sha256 of every r010 / r025 list == `lists_sha256` in `P1_<rk>/P1_5080_MANIFEST_<stream>.json` (`sample_id_validation.csv`, 180/180 True) |
| D1 (DINO re-inference) | PASS | per stream, domain 00: 256 reused samples re-inferred, argmax agreement 1.000, max abs logit diff 0.0 (6/6 streams) |
| S0 (code) | PASS | S1 and S2 call one function `fused(V, D, vk, zs)`; `vk` = identity (S1) or K2 (S2) is the only difference |
| S0 (data) | PASS | S2 path with K2 = identity reproduces S1 bitwise (places365, r 0.10, domain 00) |
| S1-parity | PASS | r 0.50 mean H: A101 77.15809 == E2 A101 seed 1; A111 77.56857 == E2 A111 seed 1 (exact) |
| S2-parity | PASS | 1080 recomputed ViT-only rows == `e5a_per_domain.csv` bitwise (0 mismatches) |
| r 0 closed set | available | closed DINO labels == PO_LR closed labels for all 15 domains; ACC only (AUROC / H N/A) |
| disk / GPU | OK | 266 GB free; one GPU job (DINO inference for missing samples, 2.5 min); no other job interrupted |

DINO reuse (`dino_reuse_manifest.csv`): 1,092,420 sample logits gathered by path from the r 0.50 DB0 files (labels asserted
equal), 1,980 newly inferred (11 per domain: 8 known + 3 unknown drop_last remainders absent from the r 0.50 lists) into the
new root `05_unknown_ratio/dino_e5/`. No existing DINO file was overwritten.

Incident: the first `eval` run (2026-11-29) stopped with `ValueError` in `roc_auc_score` on the r 0 closed-set rows (only known
samples). No output had been written. Fix: rows use `tier2_eval.safe_metr` (ACC only when every sample is known; AUROC / H NaN),
then `eval` was re-run from scratch (log `logs/e5a_full_pace_eval.txt`). Rows for r > 0 are unaffected by the fix (the same
`metr` call when unknowns are present).

Not available on this machine: r 0.75 / 0.90 (PART 7 outputs; PART 7 not run). All rows are labelled "exploratory, seed 1".
