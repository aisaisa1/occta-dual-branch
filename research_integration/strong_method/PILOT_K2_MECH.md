# K2 oracle mechanism: which moment carries the unknown-population gain? (descriptive identification)

Frozen 2026-12-02, committed before any number of this study was computed. CPU only, RTX 3060 stored logits, IN-C sev 5,
6 OOD streams x 15 domains x seeds 1-3, stored ratio 0.50 (no subsampling). Labels used ON PURPOSE (oracle populations).
Code: `research_integration/strong_method/diag/k2_mech.py`. Context: E4 / A1 / CCMA stage 0 show that K2 moments from
true unknowns give the best H and from true knowns the worst; CCMA stage 1 shows that score-selected unknowns do not.

## Arms (per batch of 64; EMA 0.9 on mu and sd separately, as K2; transform applied to the whole batch)
Population X in {KN (true knowns), RND (random, label-blind), UN (true unknowns)}: N = 32 drawn uniformly without
replacement inside the batch within the label group (all members if fewer than 32; fallback to the whole batch if the
group has < 2 members), draw seed fixed per (stream, seed, domain). Reference ALL = whole batch (= K2).
- **X-both:** mu and sd from X.
- **X-mu:** mu from X, sd from ALL.
- **X-sd:** mu from ALL, sd from X.
Plus K-all and none. 11 arms.

## Logged per arm and domain
ACC, AUROC, H (configs FK = F+K2 and PACE, fusion as PILOT_PACE_ABL); after calibration, for the F (ViT) logits:
mean and sd of lse over knowns and over unknowns, energy gap = mean lse(known) - mean lse(unknown), d';
median over dims of sd_cal / sd_src; ||mu_cal - mu_ALL|| / ||sd_src||; mean ||f~|| (calibrated feature norm) for knowns
and unknowns.

## Gate
K-all and none reproduce logs/pilot_pace_abl.json A1 (FK and PACE ACC/AUROC/H) to 1e-6.

## Pre-stated reading (descriptive; no method decision)
Let G(X, m) = H(X-m) - H(K-all), FK config, 90 units.
- "mean carries it" if G(UN, mu) >= 0.7 G(UN, both) and G(UN, sd) <= 0.3 G(UN, both); "scale carries it" symmetric;
  otherwise "both / interaction".
- The same decomposition is reported for KN (what makes known-only moments harmful).
- Energy view: whether the UN gain comes from raising known energy, lowering unknown energy, or shrinking their spread
  (reported, no threshold).
Point 3 of the plan (cross-dimension correlation) is considered only if the reading identifies the scale component.
