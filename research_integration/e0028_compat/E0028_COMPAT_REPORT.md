# E0028 engineering recovery — compatibility report (2026-11-14)

Status: **E0028 remains BLOCKED.** The code is ready. No E0028 GPU job has run, and no VAL window or probe outcome has been
produced or inspected. Resuming requires a GPU prefix-only parity preflight (§5).

## 1. Shared runtime: what changed (shared file left untouched)

| Version | Size / SHA256 (prefix) | Evidence |
|---|---|---|
| Archive, 6 Nov | 48,061 B / `8a56efef` | `DOCO_RESEARCH_ARCHIVE/.../preprocessing_table1/runtime.py` |
| Compiled, 8 Nov 12:53 (last known before the overwrite) | 50,011 B, source not recovered | `__pycache__/runtime.cpython-39.pyc`, copied to `p3b_core/e0028_compat/evidence/` (`d4cff2cc`) |
| Current shared, written 14 Nov 12:11 by another process | 39,523 B / `2c0180d6` | not used by E0028 |

How the current shared file differs from the archive:
- `load_boundary_state(path, model, index, protocol)` lost `expected_checkpoint_sha256` and `expected_initial_state_sha256`.
  It accepts only schema **v1**, but every P1 boundary state is schema **v2**.
- `save_boundary_state` lost `compact`; `_compact_mutable_model_state` and `IndexedDataset` were removed.
- 28 of 54 code objects differ from the 8 Nov bytecode.

Consequence: the current file cannot load P1 boundaries. This caused failure F0009.

Other files in the package:
- `protocol.py`, `path_util.py` and `__init__.py` match the archive.
- `artifacts.py` differs from the archive but is byte-identical to the version the 8 Nov `.pyc` was compiled against (size 9,917, mtime 7 Nov 17:01).

## 2. Archive vs 8 Nov bytecode, for every runtime function on the E0028 path (normalised opcode comparison)

| Function | Result |
|---|---|
| `load_native_config`, `build_native_model`, `install_target_transform`, `p1_build_eval_transform`, `tensor_hash`, `runtime_config_identity`, `_clone_state_dict` | identical |
| `load_boundary_state` | Only difference: device placement of restored `adapted_prompt_stats`. The archive uses the model's existing device or the prompt device; 8 Nov uses `.to('cpu')`. **CORRECTED after the GPU preflight (§6): this is NOT numerically irrelevant.** On CUDA, `stats[2].to(prompt.device)` returns the *same* tensor. `_refine_existing_prompt` wraps it as the Parameter, so the AdamW step overwrites the saved prompt in place, and the EMA becomes (1−α)·new + α·new. |
| `validate_runtime_contract`, `runtime_config_identity_for_arm` | `TRANSFORM_SPEC[arm]` vs `TRANSFORM_SPEC[transform_arm(arm)]`; `transform_arm('P1') == 'P1'`, so identical for P1 |

The P1 stream itself ran on 8 Nov 01:33–02:40, before the 12:53 source. So no version is *provably* the one P1 used. Equivalence
therefore rests on the run-time gate already built into the frozen runner: every prefix batch and every NATIVE window batch must be bitwise
equal to the P1 cache, or the run aborts.

## 3. Code added (new files only; no shared or frozen file modified)

`research_integration/e0028_compat/`:
- `_runtime_archive_20261106.py`: verbatim archive copy, SHA-pinned. It sits at depth 2 so that `REPO_ROOT` and `IMAGENET_ROOT` resolve
  exactly as in the shared location (this is asserted).
- `__init__.py` — `install_runtime()`:
  - registers the archive under the shared module name **in the E0028 process only**;
  - pins sibling SHAs;
  - refuses if the shared runtime was imported first.
- `stream_start.py`, gaussian_noise only:
  - `make_stream_start_model`: P1 stream start in P1's order. Install P1 transform → `load_native_config` (seed 1) → determinism
    flags → `build_native_model` (DOCO + `obtain_src_stat` on P1's `DATA_DIR = D:\datasets\DOCO`). It requires the full runtime contract
    (source mean/std hashes, initial prompt hash, optimizer, FIFO) and the config identity hash to equal P1 `INITIAL_STATE.json`.
  - `PrefixGuard`: handles only the first 20 `step` calls.
- `run_e0028.py`: same CLI as `run_p3b`. It verifies the SHA of every frozen file, then calls the **unmodified** `run_p3b.execute`.
  `--prefix-preflight` builds the model and replays batches 0–19 only.
- `test_e0028_compat.py`: CPU-only tests.

Unchanged and SHA-pinned (all older than the DEV runs at 07:55): `run_p3b.py`, `admission_rules.py`,
`source_calibration.json`, `L.npy`, `L_shuf.npy`, `group3.npy`, `oracle_ub/run_ub.py`, `hguc_e0/update_e0.py`, `hguc_e0/run_e0.py`,
`hguc_e1/run_e1.py`, `imagenet/method/doco.py`.

## 4. Frozen-protocol equivalence

- **Native prefix vs evaluation window.** `VAL_PROTOCOL_GEO_K.md` pre-registers "bitwise native replay of batches 0–19, window 20–39,
  disjoint probe 40–55" for every VAL domain, and `run_p3b.LAYOUT['gaussian_noise'] = 20` predates any VAL outcome. Native batches
  0–19 are therefore the registered prefix, not a substitution.
- **Selector-controlled batches.** No selector-controlled batch is replaced. `PrefixGuard` accepts a call only if it is the next native
  prefix batch: arm `NONE`, mask equal to the cached native mask, and paths equal to native batch b. After 20 calls it unconditionally
  delegates to the frozen `oracle_ub.step`. All 20 window batches of every arm (20–39) therefore run the frozen path, including:
  - the K_t assertion;
  - exactly one optimizer step;
  - the bitwise NATIVE window check.
- **Gaussian prefix mechanism.** Gaussian batch 0 is DOCO's 50-step bootstrap. That is native behaviour at stream start, and it is the only
  reason the prefix uses a plain native forward instead of `step('NONE')`. Batches 1–19 are refine steps, and the plain forward equals
  `step('NONE')` by construction (identity gradient hook, forced mask = own mask). Batches 0–19 are checked bitwise on logits and mask.
- **Cache layout (verified).**
  - Gaussian K over batches 0–19: 28, 30, 28, 16, … (bootstrap at batch 0).
  - All batches 1–39 have K > 1, so the window is in the refine regime.
  - Window and probe image sets are disjoint; the probe has 1,024 images.
  - After the prefix, the guard asserts an adapted prompt exists and the FIFO is full.
- **Unchanged frozen elements.** Rules, thresholds, calibration, seeds (`5000 + 100000·offset`), arms, commands, EVAL_AFTER (10, 20),
  metrics and VAL criteria are unchanged.
- **Domain context (inherent, not a deviation).** Gaussian starts the stream: its pre-window state has seen 20 batches, while
  motion, zoom and frost carry earlier domains. This should be reported with the per-domain results.

## 5. Tests and remaining risks

CPU tests: **7/7 PASS**.
- The archive is installed and used by `update_e0`; the shared runtime is imported nowhere; the shared file's SHA is unchanged.
- The compat layer refuses if the shared runtime was imported first.
- The archive `load_boundary_state` passes every identity gate on the real v2 predecessor states of motion, zoom and frost. Prompt,
  statistics, FIFO (512) and train_info restore equal to the file contents, and a wrong checkpoint hash is rejected.
- `PrefixGuard`: exactly 20 prefix calls, delegation afterwards, refusal of a wrong arm, mask or paths, and detection of a 1e-7 logit change.
- Gaussian cache layout.
- Entry-point imports, frozen SHAs and layout constants.
- Config identity hash under P1's `DATA_DIR` equals `INITIAL_STATE`.

Remaining risks; they can only be settled on the GPU:
1. Whether `obtain_src_stat` reproduces P1's source mean/std bitwise. This depends on the seeded shuffle order and on
   `D:\datasets\DOCO\ImageNet` being the same files P1 read. It is checked by the contract hashes; the run aborts on mismatch.
2. Bitwise parity of the 50-step bootstrap and of batches 1–19 for gaussian.
3. Parity of the archive `load_boundary_state` for motion, zoom and frost on a real model, including the CUDA RNG restore.

**Minimal next step (needs approval, about 5 min of GPU, no VAL outcome):** run `run_e0028 --prefix-preflight` for gaussian_noise and
motion_blur. If both are all-bitwise, the registered queue can resume through `run_e0028` with the frozen arguments. If gaussian fails,
gaussian stays BLOCKED and E0028 can at most be INCONCLUSIVE under criterion 4.

## 6. GPU prefix-only preflight (approved; run 2026-11-14 13:50–13:53). Result: FAIL on both paths

No window batch, probe batch or selector was touched. Artifacts are in `e0028_compat/preflight/failed/` (JSON record, log, gpu_logs).

**gaussian_noise: FAIL (data availability), parity PASS up to the failure.**
- Stream-start build: PASS. The runtime contract equals P1 `INITIAL_STATE`:
  - source std `d02947c7…` and source mean `3a958354…`;
  - config identity `d9e2641b…`;
  - initial prompt, optimizer and FIFO.
- `samples.npz` SHA `336cb544…`.
- Batches 0–12, including the 50-step bootstrap at batch 0: batch identities, logits and routing masks are all **bitwise equal**.
- It stopped at batch 13: `E:\DOCO\PLACES365-C\gaussian_noise\5\val_256\smoke_0046.JPEG` does not exist.
- The `E:\DOCO` mirror (update_e0 `DATA`) lacks 4 gaussian images, in batches 13, 27, 41 and 44, which span prefix, window and probe.
  P1's original root `D:\datasets\DOCO` has all 3,584. All 3,580 files present on both roots are byte-identical (SHA256).
  Motion, zoom, frost and the DEV domains are complete on E:.

**motion_blur: FAIL (parity) at batch 1.**
- Boundary restore (glass v2, SHA `49a7ce97…`): PASS on every component. Schema, checkpoint `32aa17d6…`, initial state `db520535…`,
  protocol `bdde0a38…`, prompt, adapted statistics, FIFO (512), train_info, and torch-CPU, CUDA, numpy and python RNG are all equal.
- Batch 0: bitwise equal.
- **Batch 1: logits not bitwise equal**, while the routing mask is equal (0 disagreements). Native gradient norm .2043, step norm 7.8416.
- The exact logit discrepancy was not captured: the frozen `step()` returns only the boolean.
- Root cause: the aliasing above. It is introduced by the archive's `load_boundary_state`, not by DOCO or the cache. It affects motion,
  zoom and frost, but not gaussian (its statistics are created natively on CPU by the bootstrap).

**Minimal corrections (not applied; they need approval and a repeat of both preflights):**
1. Restore `adapted_prompt_stats` on CPU, i.e. the 8 Nov semantics. Either load the preserved 8 Nov bytecode for that function, or change
   the one comprehension in the compat copy and prove opcode identity with the 8 Nov `load_boundary_state`.
2. Read target images from P1's original root `D:\datasets\DOCO` (the paths recorded in the P1 cache), using an override of
   `update_e0.DATA` inside the E0028 process only.
3. Diagnostics only: capture the max |Δlogit| at a boundary-path mismatch.

No parity assertion is relaxed by any of these.

## 7. Repairs applied (approved 2026-11-14) and repeated preflight: PASS on both paths

Repairs, in the isolated layer only:
1. **F0011.** `_runtime_compat_20261114.py` (`d9f15e4a…`) is the archive plus one change in `load_boundary_state`:
   `adapted_prompt_stats` is restored with `.detach().to("cpu").clone()`. The function and its nested code objects are
   opcode-identical to the preserved 8 Nov bytecode, jump targets included; 47/54 code objects in all. The other differences are
   `transform_arm`, equivalent for P1. The verbatim archive copy is kept for provenance. Asserted at restore and after the prefix:
   statistics on CPU, and no storage shared with the trainable or loaded prompt. Asserted per step, with `SavedPromptWatch`:
   - the pre-step saved tensor is unchanged;
   - the new saved prompt is bitwise DOCO's EMA of the pre-step saved prompt and the post-step prompt.
2. **F0010.** `update_e0.DATA` = `D:\datasets\DOCO` inside E0028 processes only. This is the identity mapping of P1's cached paths.
   Asserted: all 3,584 registered images (batches 0–55) are present for each VAL domain, and the path list hashes to P1's
   `sample_id_sha256`. P1 recorded no per-image content hashes; content is covered by the bitwise logits. The 4 formerly missing
   gaussian images (`smoke_0024/0027/0033/0046.JPEG`, mtime 7 Nov 18:31, before P1) are in P1's recorded sample list.
   No dataset or cache file was modified.
3. Diagnostics: `LogitCapture` reports max |Δlogit| on a parity failure, in the preflight and in full runs (`parity_diagnostic.json`).
   PASS remains strict bitwise equality.

Provenance note: the shared `runtime.py` overwritten at 12:11 is byte-identical to `runtime.py.before_fix.bak` (5 Nov). No copy of the
8 Nov source exists on C:, D: or E:.

CPU tests: 11/11 PASS (`cpu_tests_20261114.log`).

GPU prefix preflight, 2026-11-14 (`preflight/PREFLIGHT_EVIDENCE.json`):

| Path | Result | Evidence |
|---|---|---|
| gaussian_noise (stream start) | **PASS** | Contract = INITIAL_STATE (source std `d02947c7…`, mean `3a958354…`, config `d9e2641b…`). Batches 0–19: ids, logits and masks bitwise equal, including the bootstrap at batch 0 and batch 13. Saved-prompt checks true at every step. Post-prefix: statistics on CPU, storage disjoint, FIFO 512. Pre-window prompt `3f7b8019…` |
| motion_blur (v2 boundary) | **PASS** | Boundary `49a7ce97…`: checkpoint, initial state, protocol, prompt, statistics, FIFO, train_info, CPU/CUDA/numpy/python RNG all equal. Batches 0–19 bitwise equal. Saved-prompt checks true at every step. Pre-window prompt `61cafa44…` |

E0028 is **engineering-ready**. Not yet verified: zoom and frost on the GPU. The same code path runs their bitwise gate at the start of
their full runs, and they abort on any mismatch. No VAL window, probe or selector has been run.
