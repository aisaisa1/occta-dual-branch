# M0 Equivalence Evidence — Forced-Native USAC

Compared:

- isolated `FORCED_NATIVE_smoke` output from `run_usac.py`, and
- certified `causal_update_diagnostic/runs/_smoke/NATIVE` output,

on the identical Gaussian severity-5, seed-1, first three batches.

| Check | Result |
|---|---:|
| Paths exact | PASS |
| Labels exact | PASS |
| Native masks exact | PASS |
| Predictions exact | PASS |
| Logit max absolute difference | `0.0` |
| Final prompt L2 fingerprint | `3135.17578125` vs `3135.17578125` |
| Final prompt sum fingerprint | `11.398075103759766` vs `11.398075103759766` |
| `train_info` SHA exact | PASS |
| ID/OOD alignment checks | 6/6 pass; max `2.77e-5` |

The forced-native path therefore reproduces the certified M0 trajectory for the
smoke prefix, including bootstrap/refinement optimizer behavior, routing, prompt
state, and merged logits. This is an equivalence result for the tested prefix,
not a claim about an unrun full benchmark.
