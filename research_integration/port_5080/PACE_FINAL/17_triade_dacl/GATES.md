# SM14 / DACL gates (A14, SM14-A1), RTX 5080

| gate | status | evidence |
|---|---|---|
| T0 | **PASS** | `sm14_unit_test` ALL PASS 16/16 on the 5080 (`t0_unit_test.txt`); make_run_sm14 output == run_sm14.py |
| T1 | **PASS** | SM14_K2_SRC = `/home/aisya/work/occta-dual-branch/research_integration/port_5080/source_stats_3060.pt` sha256 1646764d75ebaf1198311ff7ed0c128cfdc0d3bd3f07a8d1fd0f2b3addaaf6ed (final_tables_k2.py:26, used by every tables_part2 K2 row); SM14_DROOT = `/home/aisya/DOCO_5080_rw/DB0/dinov2_l14_lc` (== tables_part2 IN-C DINOv2 root; LAION-C uses its `laion_c/` subfolder as tables_part2), Places365 manifest sha256 20da5af37f30076e8f14be9c9a091080d637d2f70635709792fbbe129ac5dead |
| G0 | **PASS** | PO_LR_DACL0_ALL places365 s1 domain 0, 20 batches, tag sm14gate vs main PO_LR_ALL: logits bitwise True, used bitwise True, labels True; refine batches logged 19, dacl_ok 19, ρ finite True |
| E0 | **PASS** | T recomputed == tables_part2 'TRIADE+DINOv2+K2' places365 s1, max |Δ| 0.0; labels equal True |
