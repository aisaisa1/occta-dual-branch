# UHR-P3b frozen protocol — core hypothesis at matched capacity (2026-11-14, before any P3b outcome)

**Core hypothesis.** Corrupted-known samples with a wrong leaf prediction but tolerable hierarchical ambiguity
can contribute useful DOCO updates when independent geometric source support is sufficient. Admitting them, instead
of relying on native prompted-cosine routing or confidence, improves held-out continual H at the same update capacity.

**Deviation recorded.** `MASTER_PROTOCOL.md` made label-free candidates conditional on the UHR-P3a oracle gate. By
explicit user directive (2026-11-14), P3b runs on DEV regardless of the P3a gate. P3a's oracle headroom is reported
alongside as the bound.

## Fixed design

- Split DEV: shot_noise, defocus_blur, glass_blur; Places365, seed 1, sev 5; same windows/probes as UHR-P3a
  (20 continual batches, 1,024-image disjoint probe). Native DOCO loss/optimizer. Admission is forced to the selected mask.
  **Capacity: exactly K_t = cached P1 native count per batch, for every arm.**
- Evidence (label-free, with the arm's own saved prompt): see `admission_rules.py` docstring. Constants come from source
  data only (`source_calibration.json`, `uses_target_data: false`): support_q05 = .4279, HIER τ = .5071,
  SHUF τ = .5617, FLAT τ = .8149, flat_tol = 2 (source eligibility .994 vs HIER .979), H_TOL = 3 hops, γ = 1.
- Rules (`admission_rules.select`): NATIVE, RANDOM_K, CONF_K, GEO_K, HIER_K, **GH_K** (core: support ≥ q05 AND
  hierarchical k* ≤ 3, ranked by support, fill by support), GFLAT_K, GSHUF_K, **GHU_K** (core + redundancy-aware
  utility proxy over 3-hop groups), GU_K (geometry + leaf-redundancy proxy). Fallback fill is logged per batch.
- Logged per batch (labels only after selection): admitted known/unknown, **known with wrong leaf** (the recovered
  corrupted-known samples), distinct true classes, distinct 3-hop groups, mean support, mean MSP, overlap with native,
  step norm.
- Probe after 10 and 20 steps; **primary endpoint 20**. Paired stratified bootstrap B = 10,000.

## Pre-registered DEV criteria (no tuning; one configuration)

A candidate (GH_K or GHU_K) is **DEV-positive** iff all hold at 20 steps:
1. macro H − NATIVE ≥ +0.005 with 95% CI lower bound > 0;
2. macro H above RANDOM_K, CONF_K, GEO_K and HIER_K (point estimates);
3. macro FA_U − NATIVE ≤ +0.02.

The **hierarchy component is supported** only if, in addition, GH_K > GFLAT_K and GH_K > GSHUF_K (macro point
estimates). The **utility proxy is supported** only if GHU_K > GH_K and GU_K > GEO_K.

DEV-positive ⇒ one VAL run (gaussian_noise, motion_blur, zoom_blur, frost) with NATIVE, RANDOM_K, GEO_K and the
frozen candidate under the same criteria 1–3. Only then CONFIRM (`MASTER_PROTOCOL.md`). Otherwise: REVISE with failure
analysis. No rule, constant or threshold is changed after seeing DEV outcomes within this protocol version.
