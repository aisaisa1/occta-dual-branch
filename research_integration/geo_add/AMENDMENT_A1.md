# GEO-ADD amendment A1: ADD_RAND on the Stage 2 streams (recorded before any Stage 2 data)

- **When:** written 2026-11-16, after Stage 1 ADD and ADD_RAND finished on Places365 and while DROP was running. No Stage 2 run had started, so no Stage 2 data had been seen.
- **Why:** on Places365, ADD − A0 is ΔH +0.737 pp, but ADD − ADD_RAND is only +0.028 pp (per-domain SE 0.14; 10/15 domains positive). Stage 2 as frozen runs only ADD, so it cannot tell a geometry effect from a "more updates from rejected images" effect.
- **What is added:** after the frozen pipeline finishes, ADD_RAND runs on textures, inaturalist, sun, ssb_hard and ninco, with the same code, the same RNG rule and the same gates. It runs **only if** Stage 2 ran.
- **Unchanged:**
  - every frozen rule and verdict in PROTOCOL.md §5, including the Stage 1 gate, the Stage 1 verdict and the Stage 2 verdict;
  - the code (`add_lib.py`, `run_add.py` and the other frozen files keep their hashes in `FREEZE.json`).
- **Added rule (reported next to the frozen verdicts; it does not replace them):**
  - six-stream ΔH(ADD − ADD_RAND) ≥ τ → GEOMETRY-SPECIFIC;
  - six-stream ΔH(ADD − ADD_RAND) in (0, τ) → GEOMETRY-WEAK;
  - six-stream ΔH(ADD − ADD_RAND) ≤ 0 → NO GEOMETRY ADVANTAGE.
  - Also reported: six-stream ΔH(ADD_RAND − A0), the "rejected-sample expansion" effect.
