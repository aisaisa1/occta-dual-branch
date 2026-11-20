# GEO-T1 engineering preflight: **ALL PASS** (2026-11-15, 14:07–14:39)

- **Protocol:** `BENCHMARK_PROTOCOL.md`, SHA256 `f6dc2987…6b8f`.
- **Freeze file:** `FREEZE.json`, 372 entries. `--verify-full` printed OK. It covers:
  - the GEO-FC frozen code, and all 75 GEO-FC Places365 result files;
  - all six P1 streams' `INITIAL_STATE`, `RUN_MANIFEST`, `STREAM_COMPLETE`, and the 90 × (`metrics.json`, `boundary_state.pt`, `samples.npz`);
  - checkpoint, source bank and shared runtime.
- **Evidence:** `logs/preflight_chain.txt`, `logs/pf_*.log`, `runs/{equiv,preflight,det1,det2}/`.

| # | Check | Result |
|---|---|---|
| 1 | CPU tests | 3/3 PASS. **Six streams:** COMPLETE, protocol `bdde0a38…`, official 15-domain order, 156 batches × 64, 4,992 known + 4,992 unknown per domain, severity 5, sample-ID hashes equal to `RUN_SUMMARY`, `continual_reset` only at domain 0. **Shared across streams:** initial prompt, source mean and std, EMA, FIFO, optimizer, β. **Metric parity** on all 90 P1 domains (ACC 1e-7, AUC 1e-6, runtime tolerances). Aggregation rule tested |
| 2 | Hash verification | OK, including the GEO-FC Places365 results unchanged |
| 3 | Runner equivalence | New runner on places365 GEO, 10 batches = GEO-FC `det1`, **bitwise in every array** (pred, negent, used, own, support, labels) |
| 4 | Stream-specific A0 parity, domain 0 | **textures, inaturalist, sun, ssb_hard, ninco:** logits and routing masks bitwise P1 at 156/156 batches. ACC and AUROC equal `metrics.json`. Boundary all-equal to P1. Each stream start passes its own runtime-contract and config-identity check against that stream's `INITIAL_STATE.json` |
| 5 | Resume | textures domain 1, from this runner's own domain-0 checkpoint: bitwise P1 at 156/156, boundary all-equal |
| 6 | Determinism | GEO textures domain 0, 10 batches, two processes: bitwise equal in every array |
| 7 | Per-batch GEO gates | Routing once, FIFO once, \|used\| = own K_t, used = top-K. Batch-0 own mask = P1 on places365 (equiv) and textures |

**Peak reserved VRAM:** 5.3–7.4 GiB (A0 ssb_hard 7.4).
