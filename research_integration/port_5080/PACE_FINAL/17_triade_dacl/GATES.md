# SM14 / DACL gates (A14), RTX 5080

| gate | status | evidence |
|---|---|---|
| T0 | **PASS** | `sm14_unit_test` ALL PASS 16/16 on the 5080 (`t0_unit_test.txt`); make_run_sm14 output == run_sm14.py |
| T1 | **PASS** | SM14_K2_SRC = `research_integration/port_5080/source_stats_3060.pt` (the file final_tables_k2.py:26 loads for every tables_part2 K2 row), sha256 1646764d75ebaf1198311ff7ed0c128cfdc0d3bd3f07a8d1fd0f2b3addaaf6ed; SM14_DROOT = `$DB0_OUT/dinov2_l14_lc` (== tables_part2 BENCH imagenet_c dino), per-file sha256 of the 15 Places365 domains in `gates.json` |
| G0 | pending | GPU; waits until SM13 stage 2 has finished (researcher order) |
| E0 | pending | analysis |
