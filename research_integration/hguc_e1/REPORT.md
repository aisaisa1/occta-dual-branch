# E1 source-anchored direction screening: measured result

**Decision: REVISE.** A taxonomy-conditioned source risk changes the prompt gradient while preserving native admission, and helps in one blur branch, but it does not consistently beat flat source preservation or shuffled taxonomy and increases unknown acceptance on shot noise.

## Exact experiment

Protocol and formulas: `E1_PROTOCOL.md`. Source feasibility and SHA256 provenance: `E1_FEASIBILITY.md` and each `trials/<domain>/preflight.json`. The class set is 12 deterministic clean-source calibration images, not a target-label-derived cohort. The frozen raw source CLS and 1,000 source prototypes share the exact P1 backbone checkpoint. Flat, real-WordNet and shuffled-WordNet arms differ **only in the source rival chosen per class**; they all add a source-only margin-risk gradient with norm `0.25 × native-gradient norm` before the existing AdamW step. No target label, target parent pseudo-label, new pretrained model, or new update-image selection is used.

The same E0/P1 pre-intervention mutable state and the same native-routed target batch were restored for all five arms per domain. Native-admitted counts (known/unknown) were glass **33 (22/11)**, defocus **19 (16/3)** and shot **34 (22/12)** in *every* arm. One native refine step per arm; P1 severity 5, seed 1, Places365 OOD, target transform and DOCO loss unchanged. Glass, defocus and shot used distinct E0 held-out probes of 128 known + 128 unknown each, kept in mixed order. They are disjoint from current update batches, but previously observed corrupted views of those physical identities in the continual prefix are possible. A0 output logits were bitwise equal to the P1 cached native branch outputs, and all A0 pre/post held-out metrics exactly matched E0-B.

## Held-out outcomes (post minus pre, fractions)

| Domain | Arm | ΔACC | ΔAUROC | ΔH | ΔFR_S | ΔFA_U | Total-gradient cosine to native | Live step norm |
|---|---|---:|---:|---:|---:|---:|---:|
| Glass blur | A0 native | +.0078 | +.0070 | +.0078 | +.0078 | +.0156 | 1.000 | 7.8352 |
| Glass blur | A1 norm-only | +.0078 | +.0070 | +.0078 | +.0078 | +.0156 | 1.000 | 7.8348 |
| Glass blur | A2 flat | +.0312 | +.0049 | +.0236 | +.0078 | +.0312 | .972 | 7.8340 |
| Glass blur | A3 real hierarchy | +.0312 | +.0053 | +.0237 | +.0000 | +.0078 | .971 | 7.8348 |
| Glass blur | A4 shuffled | +.0234 | +.0042 | +.0179 | +.0000 | +.0391 | .972 | 7.8343 |
| Defocus blur | A0 native | +.0234 | +.0161 | +.0212 | -.0938 | +.0469 | 1.000 | 7.8426 |
| Defocus blur | A1 norm-only | +.0234 | +.0161 | +.0212 | -.0938 | +.0469 | 1.000 | 7.8433 |
| Defocus blur | A2 flat | +.0156 | +.0164 | +.0162 | -.0859 | +.0391 | .970 | 7.8424 |
| Defocus blur | A3 real hierarchy | +.0312 | +.0162 | +.0263 | -.0859 | +.0391 | .969 | 7.8433 |
| Defocus blur | A4 shuffled | +.0156 | +.0158 | +.0160 | -.0859 | +.0391 | .969 | 7.8436 |
| Shot noise | A0 native | +.0000 | -.0009 | -.0004 | -.0625 | +.0156 | 1.000 | 7.8395 |
| Shot noise | A1 norm-only | +.0000 | -.0011 | -.0005 | -.0625 | +.0156 | 1.000 | 7.8395 |
| Shot noise | A2 flat | +.0000 | -.0009 | -.0004 | -.0625 | +.0469 | .970 | 7.8389 |
| Shot noise | A3 real hierarchy | +.0000 | -.0016 | -.0007 | -.0625 | +.0547 | .970 | 7.8395 |
| Shot noise | A4 shuffled | +.0000 | -.0006 | -.0003 | -.0625 | +.0156 | .971 | 7.8401 |

AUROC is ID-positive negative-entropy on classifier logits; `H=2×ACC×AUROC/(ACC+AUROC)`. FR_S/FA_U replay native FIFO/KMeans on a read-only probe stream. Complete pre and post values, gradient/source-risk norms, optimizer-produced and saved-EMA displacement, source margins/violation counts, runtime and VRAM are in `trials/*/results.csv`.

## Paired comparisons and mechanism check

| Domain | A3 − A2 ΔH | A3 − A4 ΔH | A3 − A0 ΔH | A3 − A0 ΔFA_U |
|---|---:|---:|---:|---:|
| Glass blur | +.0001 | +.0058 | +.0159 | -.0078 |
| Defocus blur | +.0100 | +.0102 | +.0051 | -.0078 |
| Shot noise | -.0003 | -.0004 | -.0003 | +.0391 |
| Unweighted 3-domain macro | +.0033 | +.0052 | +.0069 | +.0078 |

Source-only risk gradients on actual prompts were finite and nonzero; A2/A3/A4 total/native cosines were .969–.972, versus 1 for A0/A1. Actual live optimizer-step norms stayed within approximately .01 of one another; A1 norm-only produced essentially A0 outcomes, so the blur differences are not explained by gross step-size changes. On the 12 source calibration images, real ancestor-conditioned rival-margin violations were **7→6** (glass), **3→3** (defocus), and **6→5** (shot) under A3; the flat leaf-margin violation counts were **5→3**, **3→3**, and **5→4**. A3 does not uniquely reduce these counts, so a source-margin mechanism is not established by the counts alone.

Runtime including model setup, source verification and all five arms: **50.0/46.8/47.5 s** (glass/defocus/shot). Peak allocated CUDA memory per trial: **3920/2597/4013 MiB**. Four CPU tests passed, including float64 gradcheck and source-provenance validation; `E1_VALIDATION.json` independently checks all 15 results, identical pre-arm mutable checkpoints and A0 cache/E0 parity. `E1_PAIRED_OUTCOMES.csv` contains per-domain and macro paired effects. No full benchmark was run.
