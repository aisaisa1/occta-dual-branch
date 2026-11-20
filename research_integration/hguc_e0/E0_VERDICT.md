# E0-B verdict: REVISE

**Three matched-count, P1-state counterfactual branches executed** (glass blur, defocus blur, shot noise; six arms each), on distinct held-out physical image identities. The original routed-only protocol had no feasible full match in the bounded window. The executed branches are the separately frozen forced-admission oracle amendment, not a deployable method. `E0_B_VALIDATION.json` confirms the per-arm pre-state checkpoints are equal, probe hashes agree within a branch, prefix logits replay P1 bitwise, and no probe image identity is shared across branches.

| Domain | k (oracle/controls) | Near ΔACC | Near ΔAUROC | Near ΔH | Near ΔFA_U | Random ΔH | CONF ΔH | FAR ΔH |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Glass blur | 3 | +0.0000 | +0.0184 | +0.0058 | +0.0000 | +0.0190 | -0.0001 | -0.0001 |
| Defocus blur | 4 | +0.0156 | +0.0175 | +0.0166 | +0.0312 | +0.0168 | +0.0015 | +0.0067 |
| Shot noise | 2 | -0.0078 | -0.0103 | -0.0089 | +0.0312 | -0.0001 | -0.0000 | -0.0174 |

Near-oracle beat FAR on ΔH in all three branches, but **lost to RANDOM in all three** (macro paired near-minus-random ΔH = -0.0074). Against CONF it was mixed: positive in the two blur branches, negative on shot noise. Glass CONF and FAR selected exactly the same three images, so they are a single distinct control there. The shot-noise near update harmed H and increased unknown false acceptance by 0.0312. Defocus near also raised FA_U by 0.0312. Native admission selected 19–34 images, including unknowns, versus 2–4 known-only oracle/control images; its outcomes are not count-matched comparisons.

The matched controls have equal count, one native optimizer step, the same P1 corruption and batch position, and confidence/entropy calipers. Realized prompt-step norms were approximately 7.83 across arms; HIER-NORM matched the native live-step norm posthoc, while original gradient norms differed. **Native routing score, source-feature distance, true class and admission status were measured but not matched**. Only one seed and one OOD stream were tested; three different continual domains are not independent seeds. No defensible inferential CI or incremental hierarchy claim follows from these small, selected branches.

**Decision: REVISE.** The near-error mechanism is not supported beyond simpler random selection here, and open-set preservation is inconsistent. A separate validation set would need larger class-/routing-/feature-distance-matched error cohorts, independent seeds and OOD streams, and a label-free selection rule before HGUC/HETU design. No method implementation is warranted by E0-B.
