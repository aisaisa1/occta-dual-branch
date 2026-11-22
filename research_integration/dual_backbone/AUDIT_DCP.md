# DCP architectural audit (2026-11-21; CPU only; no harness implementation, no GPU)

## 1. Prompts in VRDD (verified in imagenet/method/vpt.py and method/doco.py)
- `PromptViT.prompts` = nn.Parameter [1, P, 768], P = OPTIM.DOCO_PROMPT_NUM = 8, VPT xavier-uniform init
  (bound sqrt(6 / (3*16*16 + 768)) = 0.0625; norm about 2.8). Injected at the **input layer only**, right after CLS:
  [CLS, P_1..P_8, 196 patches]. Single injection point: `prompt_injection`, used by `forward_features` and
  `layers_cls_features_with_prompts`.
- Per batch DOCO re-creates `prompts` as a new Parameter from the saved tensor (`adapted_prompt_stats[2]`, EMA with
  alpha 0.999 = 0.001 old + 0.999 new), rebuilds AdamW (lr 0.1; VRDD PO_LR keeps the AdamW state and uses lr x 6.5 for
  refine steps), refine_step = 1, warmup (bootstrap, batch 0) = 50 steps, reg_beta 0.5, min_samples_for_adapt 1.
- Uses of the prompted forward inside one DOCO.forward(x): (a) routing features when an adapted prompt exists
  (forward_features on the full batch, cosine to head weights, KMeans pool); (b) adaptation forward_and_adapt(x_id); its
  pre-step output is the prediction of the admitted samples; (c) inference of the rejected samples model(x_ood) after
  the step; (d) model(x_id) when no adaptation happens.
- **Classification vs detection.** The 8 prompts of a VRDD arm serve that arm's classification and its own routing. VRDD's
  detection score comes from a *separate* arm (PO_LR_ALL, its own prompts and run, energy). DCP is applied **only to the
  classification arm (PO_LR)**; detection stays PO_LR_ALL energy, unconditioned (the existing 5080 outputs can be reused).
  VRDD-1x (energy of the classification logits) is therefore not the DCP detector.
- Routing decision (fixed): routing forwards run **unconditioned** (tokens None -> native expand), so DCP changes the
  representation, not the admission rule. Admission still differs indirectly because the prompts evolve differently.

## 2. Per-sample prompts [B, 8, 768]: implementation and parity (dcp.py, dcp_unit_test.py)
- DCP patches `prompt_injection`: P.expand(B) + U(P, D) with D the DINO tokens of exactly the images of that call; a size
  check refuses mismatched tokens. The harness must set the tokens per call: x_id -> D[id_mask], x_ood -> D[~id_mask].
- **S0 CPU unit test** (pinned ViT-B augreg2, native doco.forward_and_adapt loss, 4 synthetic images, synthetic tokens):
  | Check | gate0 | wo0 |
  |---|---|---|
  | T1 forward at init == native (bitwise) | True | True |
  | T2 dL/dP at step 1 == native | True | True |
  | T4 3-step trajectory with frozen read-out == native (bitwise) | True | True |
- Pitfall found and fixed in the test: `copy.deepcopy` keeps the patched closure of the original model, so the module must
  be installed after any copy (the harness builds the model per domain process, so it installs once per process).

## 3. Gate and gradient flow (T3, lr_P 0.1, lr_U 1e-4, 3 steps)
| step | gate0: dg | gate0: dW_q / dW_v / dW_o | wo0: dW_o | wo0: dW_q / dW_v / dg |
|---|---|---|---|---|
| 1 | 3.20 | 0 / 0 / 0 | 95.6 | 0 / 0 / 0 |
| 2 | 3.90 | 0.0018 / 0.012 / 0.010 | 123.6 | 0.22 / 1.55 / 0.087 |
| 3 | 0.18 | 0.0002 / 0.0009 / 0.0007 | 4.8 | 0.012 / 0.043 / 0.0035 |
Offset norm after 3 steps: gate0 7.2e-4, wo0 0.103 (prompt norm about 2.8).
Reading: with g = 0 the gate itself learns, but the read-out gets zero gradient at step 1 and gradients proportional to g
afterwards, so it barely learns. **Chosen init: wo0** (W_o = 0, g = 1 trainable): parity-safe (bitwise), W_o learns
from step 1, the other projections from step 2. Gate magnitude is then reported as ||W_o||, ||g|| and the offset norm.
lr for the read-out cannot be the prompt lr (0.1 / 0.65 with AdamW would move every weight by about 0.1 per step); it is
fixed at lr_U in {1e-4, 1e-3}, chosen once in S2 (two-point, preregistered), weight decay 0.

## 4. Loss and what it can (not) teach (frozen definition)
L = L_stat + 0.5 L_reg on admitted samples (native forward_and_adapt, unchanged), one persistent-AdamW step per batch over
{P (lr x 6.5), read-out (lr_U)}; DINO frozen, no gradient. Bootstrap (batch 0, 50 steps) is native and the read-out is not
trained there (it is not part of DOCO's model_state reset).
- L_stat = ||std_B(CLS) - src_std|| + ||mean_B(CLS) - src_mean||: permutation invariant over the batch; it rewards
  source-like batch moments, **not** per-sample class correctness. DINO semantics are used only if per-sample
  conditioning is the easiest way to lower the moment mismatch.
- L_reg = ||S(prompted CLS) - S(raw CLS)||_F: anchors the pairwise similarity of the adapted features to the **raw,
  corrupted** ViT features. It penalises any relational change, including semantically correct corrections DINO could
  supply. It protects against collapse but works against semantic use.
- DINO patch tokens also carry corruption / style information. Within one batch all images share the corruption, so the
  **shuffled-token control (tokens of another image of the same batch)** keeps domain-level information and removes
  per-sample semantics: DCP > shuffled means per-sample semantics are used; DCP ~ shuffled means the gain is domain-level
  compensation (which a shared prompt can already learn).
- Not in the frozen version: replacing the L_reg anchor by DINO similarity (relational anchor). Only as a later, separately
  approved variant if DCP fails for this reason.

## 5. Controls and measurements
Ablations: paired DINO tokens (DCP) vs shuffled tokens; CLS-only conditioning (1 DINO token); read-out frozen (= PO_LR,
parity); DOCO_DCP (native optimizer, VRDD specificity); system baselines VRDD + DINO and DOCO + DINO (LOGP, E1).
Per batch: ||W_o||, ||g||, offset norm / prompt norm, gradient norms per parameter group, L_stat and L_reg, n admitted.
Per domain: ACC, AUROC and H (PO_LR_ALL energy, and the D1 fused detector), prediction entropy and predicted-class
histogram entropy, feature drift (mean cosine of conditioned vs PO_LR CLS on identical samples), rescue / harm vs PO_LR
on identical samples.

## 6. Causality
DINO tokens are computed from the images of the current batch only (as prediction of that batch); routing uses the current
batch and the FIFO pool of earlier scores (native); the update uses admitted samples of the current batch; persistent
state (P, read-out, optimizer states) passes forward only, saved at each domain end and loaded by the next domain process.
DINO tokens are computed on the fly (caching 256 x 1024 tokens per image would be about 150 GB for the dev streams);
images are read through the same PIL path and E4/DB0 transform as the cached DINO logits (exact parity possible).

## 7. Smoke and stop rules (GPU, 5080, each step needs approval)
- **S1 (about 10 min)**: (a) DINO-from-paths logits on Places365 domain 0 vs DB0 cache, max |d| <= 0.05; (b) harness PO_LR
  with DCP installed, read-out frozen (wo0), Places365 domain 0: outputs.npz logits / pred / used **bitwise equal** to the
  existing 5080 PO_LR domain 0; (c) runtime and peak VRAM. Any failure stops.
- **S2 (about 25 min)**: Places365 domains 0-1, DCP trainable at lr_U 1e-4 and 1e-3, plus shuffled at the chosen lr.
  Continue only if the chosen lr gives mean dACC vs PO_LR >= +0.3, no domain below -1.0, predicted-class histogram entropy
  >= 90% of PO_LR's, offset norm finite and > 0, and no moment-hacking sign (L_stat falling while ACC falls). Otherwise stop.
- Full dev (separate approval): H_DCP gates of DESIGN_INTERACTIVE_DB.md with all controls. No test stream.
Still to implement before S1 (harness copy, no upstream change): run_dcp.py (token routing per call, multi-parameter
persistent AdamW, read-out state saved and loaded at domain boundaries, measurements above).

## Implementation I1 (2026-11-21, harness only, no GPU run)
- `strong_method/run_dcp.py` = copy of run_xd.py (every edit asserted to apply exactly once); arms DCP_ARMS:
  PO_LR_DCPF (frozen read-out), PO_LR_DCP{4,3} (paired, lr_U 1e-4 / 1e-3), PO_LR_DCPS{4,3} (shuffled), PO_LR_DCPC{4,3}
  (CLS-only), A0_DCP{4,3} (DOCO_DCP). Read-out seed 20261121, init wo0. Prompts keep the PO_LR PersistentAdamW (lr x 6.5 on
  refine, native lr at bootstrap); the read-out has its own AdamW (lr_U, wd 0), never stepped at bootstrap or when frozen.
  DINO tokens per batch from the same canonical paths as x (PIL, E4/DB0 transform); DINO parity vs the DB0 cache on
  batches 0-1 of domain 0 is a gate (<= 0.05). The read-out and its optimizer state are saved to dcp_state.pt (hash in
  COMPLETE.json) and restored by the next domain process; prompts / prompt optimizer / routing state use the existing
  boundary_state.pt and po_state.pt. Online label-free monitors per batch in batches.csv (offset norms, ||W_o||, ||g||,
  gradient norms per group, L_stat, L_reg, prediction entropy, class-histogram entropy, DINO time).
- Bug found before any run: assigning the read-out as an attribute of PromptViT registers it as a submodule and changes
  PromptViT.state_dict (DOCO's strict reload at bootstrap and the boundary state would break); it is now stored outside
  module registration (test T10).
- CPU tests: dcp_unit_test (T1, T2, T4 bitwise; gradient flow) and dcp_harness_test (T5 per-sample alignment and no
  cross-sample leakage, T6 step-1 prompts == prompt-only AdamW and W_o moves while q/k/v/g do not, step 2 q/k/v receive
  gradient, T7 file round trip / domain switch bitwise, T8 token routing incl. routing and bootstrap without tokens,
  T9 frozen read-out, T10 state_dict unchanged): all pass. Analysis: dcp_analyze.py (s1, s2-choose, s2; synthetic test).
- S2 moment-hacking criterion operationalised before any run: L_stat mean of the second half of S2 batches below the
  first half AND dACC vs PO_LR (second half minus first half, same samples) below -0.5 pp.
- Estimates (5080): PO_LR about 2 min per 9,984-sample domain; DCP adds a DINOv2-L forward with PIL decoding on the main
  thread, about 2-3 min per domain, so about 4-5 min per DCP domain. S1 about 7 min, S2 (3 arms x 2 domains) about 30 min,
  full dev later (4 arms x 2 streams x 15 domains) about 10 h. Peak VRAM about 9-10 GiB (PO_LR 6.2 + DINOv2-L).

## Amendment I2 (2026-11-21, before any DCP run): full-dev analysis frozen
`dcp_analyze.py full` (dev = Places365 + SSB-Hard x 15 domains, lr from S2): GO iff (a) DCP alone ACC >= PO_LR + 1.0;
(b) DCP + DINO (LOGP) fused ACC >= DOCO + DINO + 1.0 and H >= DOCO + DINO + 1.0 (VRDD-based arms with the D1 detector
ZRUN(PO_LR_ALL energy, DINO energy); DOCO-based arms with ZRUN(DOCO P1 energy, DINO energy)); (c) DCP alone ACC >= shuffled +
0.5; (d) no domain with DCP alone below PO_LR - 5.0. CLS-only, DOCO_DCP and rescue / harm are reported, not gated.
Night chain (port_5080/night_chain.sh, user-authorised): S1 -> S2 -> full dev only if S2 GO -> closed-set seed 1 -> F1.

## Result note S1/S2 (2026-11-22, 5080, seed 1; reports in setup-5080 31dc6b8)
- S1 PASS: frozen read-out == PO_LR bitwise (logits / pred / used / labels), DINO parity 0.00765, runtime 294 s (PO_LR 195 s),
  peak 7.16 GiB.
- S2 **NO-GO** (frozen gate): chosen lr_U 1e-4, mean dACC vs PO_LR +0.08 pp (d0 +0.60, d1 -0.44) < +0.3. lr_U 1e-3: -0.88 pp.
  Histogram-entropy ratio 0.999 / 0.998, offset finite, no moment hacking; paired - shuffled +0.59 pp (info, 2 domains).
  Info (not gated): lr 1e-3 raised energy AUROC on d0 (77.10 vs 75.27) while lowering ACC.
- Per the frozen rule DCP stops here: no full dev, no re-tuning of lr_U or init. The relational-anchor variant (section 4) would be
  a new, separately approved design, not a continuation.
