# Overnight summary, 2026-12-08 → 2026-12-09 (RTX 5080)

Chain `port_5080/overnight_chain.sh`, log `PACE_FINAL/overnight_20261208.log`, stage table `PACE_FINAL/overnight_status.tsv`.
One GPU job at a time throughout; no OOM; peak GPU temperature 67 °C, peak VRAM 12.3 GB. No 3060 numbers, no method code,
threshold or frozen spec changed; HARNESS_TEST_RESULT.json / UNIT_TEST_RESULT.json not touched; nothing deleted.

| stage | status | key numbers | verdict (frozen rule) | GPU h | commit(s) |
|---|---|---|---|---|---|
| PART 11 A (online check) | FAIL (earlier, closed) | stream H replay 78.099 vs ON-R 78.091 | ON-R FAIL kept literally; closure amendment; not rerun | – | e9a37c2 |
| PART 11 A3/A4 (cost, outside §E) | DONE (earlier) | peak alloc 3.69 / 3.69 / 4.84 / 4.84 GiB | descriptive only | – | 628cd30 |
| PART 11 B (Fig 2(b)) | PASS | gates P8-parity + S0 PASS; K2 ΔH CI lo > 0 at all 5 ratios, both systems; smaller with DINOv2 5/5 (r 0.10: +0.33 vs +0.74) | exploratory, seed 1, replay label | ≈ 4.0 | f6162c9, 9926321 |
| PART 11 C | SKIPPED | – | A (ON-R) failed → not run per §E | 0 | f6162c9 |
| PART 12 SM12 (A12) | PASS | MLL2: dACC +0.91 (11/15 up), PACE H 77.77 vs 76.90; MLL3: dACC +0.31 | GO for PO_LR_MLL2; stopped (no other seed/stream) | ≈ 1.3 | b1b1d00, 273f96f, 177d897 |
| PART 10 gates | PASS | wrapper gate identical; G-parity 0.0; G-lin ≤ 1.6e-7; G-head unchanged | ostta, eataunient, doco valid | ≈ 0.05 | df16818, 273f905 |
| PART 10 STAMP | BLOCKED | output = mean softmax over 16 views (`imagenet/method/stamp.py:178-217`) | fails G-lin from code; not run | 0 | 3926558 |
| PART 10 B1 + B2 (seed 1) | PASS | IN-C energy ΔH ostta +2.85, eataunient −0.60 (n.s.), doco +0.49; LAION-C +5.29 / +1.07 / +0.38 | **claim G SUPPORTED** (a 2/3, b 3/3, c none) | ≈ 6.2 | 5b56b30 … d83daad, 4175a95 |
| PART 10 B3 (IN-C seeds 2-3) | DONE | pattern of seed 1 reproduced (table in `10_k2_plugin/RESULTS.md`) | outside §6 | ≈ 8.9 | 894d8d3 … feb57df |
| R1 / RTL dev (CPU, RTL-A1) | PASS gate, NO-GO | parity 2.8e-14; R1-TRIADE +0.05 H 66/90; R1-PACE +0.25 H 83/90 | both NO-GO (≥ +0.30 required) | 0 | 3926558, 8f428ab |
| R1 / RTL LAION | SKIPPED | – | no dev-GO system | 0 | – |
| Ablation per-seed export (CPU) | PASS | PACE full H: IN-C 77.57 ± 0.05, LAION-C 35.03 ± 0.20; gates ≤ 3e-14 | – | 0 | 072f53e |

GPU total ≈ 20.5 h (SM12 1.3, PART 11 B 4.0, PART 10 15.2).

## Deviations from the written plan

- SM12 ran before PART 10 (queue order), whereas the SM12 prompt places it after PART 10.
- PART 10 resumes per stream (the native script runs a stream in one process), not per domain (stated in A10).
- SM12 run files and logs are under gitignored `runs/` / `logs/` and were force-added (json/csv only), as were the
  RTL result files in `strong_method/logs/` (same convention as earlier result files there).

## Decisions needed from the researcher

1. **SM12 PASS (PO_LR_MLL2):** whether to continue to other seeds/streams; requires a new amendment.
2. **RTL parity gate:** defined by us in RTL-A1 (the referenced earlier instruction was not available); confirm or replace.
3. **STAMP in PART 10:** accept BLOCKED from code, or request a 1-domain GPU run to measure the G-lin residual as
   evidence (would not change the status).
4. **EATA-UniEnt energy column:** claim G is SUPPORTED under §6 with EATA-UniEnt failing (a) at every seed (energy ΔH
   −0.60 / −1.31 / −0.84, CI spans 0); how to word this caveat in the paper.
5. **PART 11 B wording:** Fig 2(b) carries the replay label (ON-R FAIL literal); confirm the caption.
