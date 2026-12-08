# Amendment RTL-A1 to PILOT_RTL_ID.md (R1 / RTL): data source RTX 5080

Researcher decision 2026-12-08 (overnight queue), committed before any RTL number on any machine (the 3060 dev run was
blocked: disk full, `c6c8d54`; no RTL number exists).

1. **Data source.** Stored 5080 logits only, the same roots as `port_5080/tables_part2.py`:
   - dev, IN-C: `$VRDD_WORK_ROOT/DOCO_SM/runs/{main,seed2,seed3}/<stream>/{PO_LR,PO_LR_ALL}`; DINOv2 = `$DB0_OUT/dinov2_l14_lc/<stream>`.
   - LAION-C: `$VRDD_5080_ROOT/work_laion/DOCO_SM/runs/{L_main,seed2_laion,seed3_laion}`; DINOv2 = `$DB0_OUT/dinov2_l14_lc/laion_c/<stream>`.
   No 3060 file is read except the DOCO source moments `source_stats_3060.pt`, which every 5080 K2 number already uses
   (`final_tables_k2.K2`, PROTOCOL_PARITY_5080 A1).
2. **Code.** `diag/pilot_rtl_id.py` is unchanged; `diag/pilot_rtl_id_5080.py` imports it and only replaces the data roots.
3. **Parity gate (new, before any verdict).** The reference arms T (TRIADE+K2+DINO) and P (PACE), averaged like the
   paper tables, must reproduce `TABLES_PART2_5080.json` 'TRIADE+DINOv2+K2|avg|*' and 'F+K2+DINOv2|avg|*' (table1 dev,
   table2 LAION) to ≤ 1e-9. Fail → BLOCKED, no verdict.
   *Note:* the researcher referred to "earlier instructions" for this gate, which were not available in this session;
   this definition is ours and is marked "needs confirmation" in OVERNIGHT_SUMMARY.md.
4. **Unchanged:** constants (BS 64, ρ 0.99, λ 1e-3 · tr(C)/768), arms, decision rules (dev GO iff ΔH ≥ +0.30 with
   ≥ 60/90 wins, per system; LAION-C only for a dev-GO system, CONFIRMED iff mean ΔH > 0 with ≥ 20/36 wins).
