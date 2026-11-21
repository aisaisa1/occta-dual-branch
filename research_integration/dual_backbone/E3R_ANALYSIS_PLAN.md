# Analysis plan for E3 + audit R (written 2026-11-21, BEFORE either result is read; interpretation only, gates unchanged)

E3 gates stay as in PROTOCOL_DB1_E3.md. This plan fixes how the four questions are answered.

Q1 Student gain: PO_LR_XD (best of XD05/XD10 on dev) alone ACC - PO_LR >= +1.0 (secondary gate). Report both arms.
Q2 Attribution: [(VRDD-E3 + DINO) - (DOCO + DINO)] fused ACC and H vs the D1 margin (+0.16 ACC / +0.36 H).
   "Substantive" = primary gate (>= +1.0 ACC and >= +1.0 H).
Q3 Reach: from audit R, XD - PO_LR on the SAME PO_LR-rejected knowns vs PO_LR-admitted knowns.
   Reaches rejected = gain on rejected >= gain on admitted and > 0; only easy samples = gain on admitted > 0, rejected <= 0.
Q4 Bottleneck (applied in this order):
   a. Representation: on PO_LR-rejected knowns, oracle "either branch correct" < 50% -> neither model knows them;
      better pseudo-labels cannot help; only representation change (E2) or nothing.
   b. Routing / supervision access: rej_cand (DINO correct on rejected) >= rej_branch + 10 pp AND the pool
      (rejected & fused z>0 & agree) has unknown <= 10%, label acc >= 80%, covers >= 20% of rejected knowns
      -> candidate arm XD_REJ (DINO CE also on that pool), needs its own frozen amendment.
   c. Update: E3 gains on admitted knowns but its own pool's label acc is high and the student does not improve
      (Q1 fails) or XD10 < XD05 -> the update rule / step budget limits transfer.
   If none applies cleanly, report "undetermined" rather than forcing a label.
No E2 run before this plan has been applied to both reports.
