# GEO-T1 amendment R1: reporting only, made after the run

- **What changed:** `summarize_table1.py` line 107. In the PAPER row, the `"Gap vs DOCO H (pp)"` cell changes from `0.0` to `"N/A"`.
- **Why:** BENCHMARK_PROTOCOL §5 defines the gap against the DOCO + P1 row. A value of 0.0 in the paper row wrongly implied the paper H is the reference and is comparable (it is not: the paper uses energy AUC and the original preprocessing).
- **What did not change:** no metric, aggregation, row value or decision logic. The DOCO + P1 and GEO_K rows are byte-identical in meaning, and the gap is still computed against DOCO + P1.
- **Hashes:**
  - frozen: `cca9d2ac357fa4eadd5ef01223ecf3a343f8b667a09a8ea0d948b532040fbf9c` (`FREEZE.json`, left unchanged);
  - amended: `dfb278e2995b0270e9df8ab7376720896305ff806fe9b08444db93a19e02286a`.
- **Effect on `--verify-full`:** it reports this one file as changed. Every other frozen entry verified OK after the run.
