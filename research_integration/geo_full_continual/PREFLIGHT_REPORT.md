# GEO-FC engineering preflight: **ALL PASS** (2026-11-15, 12:23–12:35)

- **Protocol:** `PROTOCOL.md`, SHA256 `b23b8938…98d9`.
- **Freeze file:** `FREEZE.json`, 51 entries, verified at the start and end of every process.
- **Evidence:**
  - `logs/preflight_chain.txt` and `logs/pf_*.log`;
  - `runs/preflight/A0/`, `runs/det1/`, `runs/det2/`;
  - `preflight/selector_check/result.json`.

| # | Check | Result |
|---|---|---|
| 1 | No other GPU research process | Only the hermes gateway (PID 18448, not a GPU job). No research python process |
| 2 | Hashes | Checkpoint `32aa…`, source bank `90bec09f…`, shared runtime `2c0180d6…`, P1 `INITIAL_STATE.json`, the 15 P1 `metrics.json` + `boundary_state.pt`, protocol and code: all equal |
| 3 | A0 native parity (domain 0 from the stream start) | Logits **and** routing mask bitwise equal to cached P1 at **156/156** batches. ACC and AUROC equal `metrics.json`. Boundary state all-equal to the P1 `00_gaussian_noise/boundary_state.pt` (prompt, saved statistics, FIFO, `train_info`, RNG) |
| 4 | GEO selector (P1 state before glass batch 0, E0024 state b0) | Hook support **bitwise** equal to the E0024 Evidence support (max \|Δ\| = 0). top-K_t (K = 24) mask equal to the frozen `set_GEO_K` |
| 5 | Self-state count | At every GEO batch, \|used\| = \|own native mask\| and used = top-K(support). `_compute_routing_features` and `_predict_id_mask` each run exactly once per batch (gated per batch, all PASS). First 10 batches: K_own 18–28; overlap with own native set 15–26 |
| 6 | Identical start | GEO domain 0 uses the same verified stream-start builder (runtime contract and config identity equal to P1 `INITIAL_STATE`). GEO's own batch-0 mask equals the P1 batch-0 mask |
| 7 | FIFO updated once | FIFO after each batch = (FIFO before + this batch's 64 scores) truncated to 512, at every batch |
| 8 | Forward order | Native `DOCO.forward` is unchanged. Only the returned routing mask is replaced: admitted logits come from `forward_and_adapt` before the step, rejected logits from `_infer_ood` after it. Validated by A0 bitwise parity through the same harness |
| 9 | Independent states | Separate per-arm checkpoint chains under `runs/<tag>/<arm>/`; one process per (arm, domain) |
| 10 | Deterministic resume | **A0 domain 1**, run in a new process from this harness's own domain-0 checkpoint, is bitwise P1 at 156/156 batches, with boundary all-equal to P1 `01_shot_noise`. **GEO** domain 0, 10 batches, in two separate processes: `outputs.npz` bitwise identical in every array, and batch logs identical |

- **Runtime:** 274.7 s (A0 domain 0) and 258.5 s (domain 1), against P1's 278.5 / 261.4 s. Peak reserved VRAM 5.3–5.4 GiB.
- **A0 reuse:** the cached P1 stream is reused as A0, because the harness reproduces it bitwise including resume (protocol §2).
- **Cosmetic only:** DOCO's ⭐ log line raises a cp1252 encoding warning in the console. It has no effect on execution.
