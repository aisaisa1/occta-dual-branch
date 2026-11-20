# E0-A failure and E0-B recovery record

E0-A failed preflight command (prior session):

```powershell
& 'C:\Users\s2\cl try\DOCO\reproduction_setup\.runtime\mamba\envs\doco\python.exe' -B -m research_integration.hguc_e0.run_e0 --phase update
```

The `--execute` flag was **not** supplied. The E0 runner checked checkpoint SHA256 and 1,088 paired archived-D/current-E image bytes, restored the P1 boundary after defocus blur, and reproduced cached P1 glass-blur logits **bitwise** for batches 0–7 (eight maximum absolute differences = 0). The original preflight artifact is now archived as `E0_UPDATE_PREFLIGHT_E0A.json`; native logs are in `gpu_logs/`.

After the eighth parity check and before any intervention or held-out evaluation, the selection diagnostics contained a `numpy.int64` count. JSON serialization raised `TypeError: Object of type int64 is not JSON serializable`. The exception path attempted to serialize the same dictionary, also failed, and the process exited. No update arm, no gradient comparison, and no held-out pre/post trial was executed. The recorded prefix batches are ordinary P1 replay, not evidence for a hierarchy effect.

At E0-A closure, the serializer was made NumPy-scalar-safe but GPU execution was not retried; **no update arm or result existed then**. This new E0-B request authorized bounded recovery and execution. P1 files, dataset images, and native DOCO remain unchanged.

The E0-A preflight's elapsed time and GPU peak were not serialized before that exception. The original failure artifact is preserved at `E0_UPDATE_PREFLIGHT_E0A.json`.

## Recovery (2026-11-13)

- Root cause: `candidate_selection()` constructed `selection_feasibility.group_counts` from `np.unique(..., return_counts=True)`, leaving `numpy.int64` values. The old `json.dumps` call in `report()` rejected them; the exception handler called the same `report()` with the invalid dictionary, masking its own BLOCKED report.
- `serialization.py` now converts NumPy scalars and arrays recursively, preserves boolean/numeric types, handles `Path`, rejects NaN/Infinity and unsupported types, and atomically writes JSON. `report_failure()` uses a safe minimal record even if the prior payload is invalid. Eight serializer tests/contract tests passed in the local `doco` interpreter; the first synthetic metric test fixture was corrected before GPU execution.
- The recovered strict routed-only batch-8 trial failed **matching feasibility**, not execution: 2 routed G1, 2 routed G3, zero complete CONF matches under fixed confidence/entropy/native-score calipers. A bounded scan of eight prespecified glass-blur positions likewise found no full routed-only match; all prefix logits were bitwise equal to P1. These failure records remain in GPU logs and the protocol amendment.
- The explicitly amended forced-admission *oracle diagnostic* used the same native loss, matched G1/FAR on confidence and entropy, and measured but did **not** match native routing score or feature distance. It executed six arms on glass blur, followed by six on defocus blur and six on shot noise. Individual results are in root `E0_UPDATE_RESULTS.csv` and `trials/{defocus_40,shot_60}/E0_UPDATE_RESULTS.csv`; state/probe validation is in `E0_B_VALIDATION.json`.
- These executed trials resolve the engineering blocker but do not retroactively validate the originally infeasible routed-only comparison. They are exploratory oracle interventions, not HGUC/HETU.
