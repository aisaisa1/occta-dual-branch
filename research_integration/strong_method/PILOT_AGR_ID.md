# Identification: agreement-gated class arbitration for TRIADE (AGR), strata + oracle ceiling

Frozen 2026-11-26, committed before any number of this study was computed. CPU only, RTX 3060 stored logits, IN-C sev 5
(dev), 6 OOD streams x 15 domains x seeds 1-3 (main / seed2 / seed3), unknown ratio 0.50. No GPU, no LAION (kept for a
later confirmatory step; note: the 5080 E9 already looked at a LAION alpha_cls sweep, so LAION is not fully pristine for
class-weight questions). Labels used ON PURPOSE (identification / oracle ceiling). Code:
`research_integration/strong_method/diag/pilot_agr_id.py`.

## Idea
TRIADE has two differently adapted ViT prompts: V = K2(PO_LR) (class branch) and A = K2(PO_LR_ALL) (score branch).
Agreement g_i = [argmax V_i == argmax A_i] is label-free. Hypothesis: when the two ViT branches agree the ViT is more
reliable than DINOv2, when they disagree DINOv2 is more reliable, so the class fusion weight should depend on g:
cls_i = w_g logsm V_i + (1 - w_g) logsm D_i (TRIADE today: w = 0.5 for both strata). Confidence-based weights failed
(pilot C3) because DINOv2 is confident when wrong; agreement is a different signal.

## System (as tables_part2 / CK2 config T)
K2 = final_tables_k2.K2, carried across the 15 domains, one instance per branch. Score (unchanged in every arm):
Z(lse A) + Z(lse D), RunningZ as tables_part2. AUROC is therefore identical across arms; only ACC changes.
Unit = (stream, domain), seed mean, 90 units. H per domain, then means.

## Q1. Strata (descriptive + criterion a)
Pooled over all knowns of all units, and per seed: share of the agree / disagree stratum; ACC of V, A, D, of the TRIADE
fusion (w = 0.5) and of the union oracle (V or D correct) in each stratum. Also, on unknowns: agreement rate, and the
AUROC of (1 - g) as an unknown indicator (descriptive).
Criterion (a): disagree share among knowns >= 10%, AND ACC(D) - ACC(V) > 0 in the disagree stratum, AND ACC(V) - ACC(D)
> 0 in the agree stratum (pooled over all knowns).

## Q2. Oracle ceiling of a two-weight rule
Grid w_agree, w_disagree in {0, 0.25, 0.5, 0.75, 1} (25 pairs). For each pair: ACC per domain, H with the unchanged
AUROC. Arms:
- base: (0.5, 0.5) = TRIADE+DINOv2+K2.
- BLIND*: best single w (w_agree = w_disagree) by mean H over the 90 units (label-selected control, not stratified).
- AGR*: best pair by mean H over the 90 units (label-selected, in-sample ceiling of the two-weight rule).
Contrasts: AGR* - BLIND* and AGR* - base: mean dH, wins / 90, Wilcoxon p. Also the per-stream table of AGR*.

## Decision (fixed now)
GO to a realistic AGR design (weights frozen from IN-C, confirmatory test on LAION; separate frozen spec) iff both:
- (a) as above;
- (b) AGR* - BLIND* >= +0.30 H with >= 60 / 90 wins, AND AGR* - base >= +0.50 H with >= 60 / 90 wins.
(The +0.30 bar for the stratification-specific part is lower than CK2's +0.50 because a two-parameter rule selected
in-sample is a weaker optimism source than per-class oracle statistics; it is fixed here before any number.)
Otherwise NO-GO; reported as such. Everything else is descriptive.
