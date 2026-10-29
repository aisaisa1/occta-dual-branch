# DOCO Component Audit: Repository Identity

## Scope

- Repository: `ekyle0522/DOCO` (local checkout at audit time).
- Audit target: tracked implementation of `imagenet/method/doco.py`, not a reproduction.
- Audit date: 2026-10-12.
- Local HEAD: `4b04be2` (`Release generated ID/OOD-L datasets`).
- Paper reference: *Back to Source: Open-Set Continual Test-Time Adaptation via Domain Compensation*, arXiv:2604.21772 / CVPR 2026.

## Source of Evidence

All behavior statements below are code-observed unless explicitly marked **paper claim** or **hypothesis**. Line numbers refer to the local checkout and should be rechecked if the checkout changes.

The paper abstract claims dynamic adaptation-conditioned ID/OOD splitting, source-statistics alignment using ID samples, structural preservation, and propagation of a learned prompt to OOD samples. The implementation audit does not assume those claims imply a particular hook or state behavior.

## Repository caveat

No `OFCL` or `AnaNC` implementation, class, or adapter was found in this checkout. Compatibility is therefore an interface-level assessment, not an integration test.
