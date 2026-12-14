# E5A full PACE (A8): reproducibility manifest

- Machine: RTX 5080 (never mixed with 3060 numbers). Branch `setup-5080`.
- Amendment A8 (`experiment_config.yaml`) committed in `8cdf0917a8de8b02e701e626ff76341ef789fb5d` before any DINO run or number.
- Code: `pace_final/e5a_full_pace.py` sha256 `d9316767c755351858abb91445f60aee7ace25b27c5f8ef0f26b12332b087e6f`
  (imports K2G / feat / to_logit from `pace_final/posthoc.py`, RunningZ / logsm / lse from `dual_backbone/final_system.py`,
  bench / routing / safe_metr / e5_stream from `pace_final/tier2_eval.py`); `pace_e5a_dino.sh` sha256
  `829c42efb60c259531ede35302c4eee317aec1f342350472d7f464d7956f2c16`.
- DINOv2-L: `dinov2_vitl14_pretrain.pth` d5383ea8f4877b2472eb973e0fd72d557c7da5d3611bd527ceeb1d7162cbf428,
  `dinov2_vitl14_linear4_head.pth` 73c5311cbe56f606deb4601363a6b96c7d5411f8b212d8ac562c5b17a92ee94f (local hub cache only).

## Lists (sha256)

| ratio | stream | sha256 |
|---|---|---|
| 0.10 | places365 | 6bb148dc9a017b4e921216d5b7bec0405276bf7aff98c5bcc8ac56485a8fff85 |
| 0.10 | textures | 6e9f0e81483c39e472a47641b16fc5d3a7695252b3d424fd14dc3b888fb218ee |
| 0.10 | inaturalist | a60255d5142926836e83683dd05e4d4889f33d175d1d50275a7a7d61dcfbfa86 |
| 0.10 | sun | 4186be35b2706aa1acae44d23ee94a99ad96682b54db4b8ce212672cfe428f0b |
| 0.10 | ssb_hard | 63a68a7f3ba53b93a7ddb693ad0707abe9f19ba811caf8b9c606ae788e1dcf15 |
| 0.10 | ninco | dd36bedafc8005837e557f4bb03cdeacd63aac74183f3d426647fa8f5e4bde99 |
| 0.25 | places365 | adba3d3db25f2c50d9b553e62d3bdff05b46ff45f8731a8044b27d53947a6ce6 |
| 0.25 | textures | 22cd9d4de4d167f58cb1b619c7e0a48e0d1b7331952870afb8a3f88b28bb269d |
| 0.25 | inaturalist | 3a6ff35830d70294b860ec151a8d67061c89bf816dbdb242e4fb666683639667 |
| 0.25 | sun | 9865bfaf6486a99e885c3c73ffdeac351ecbc43e61b2d6119d75dcdf0adfe6ed |
| 0.25 | ssb_hard | 92207a9f7c5b8430647c63051f5325949522c26982e885f7cd568065306d5f6c |
| 0.25 | ninco | 1a118d50d92182e66fd6921cb6a56fa1d1f4edae14f979135db8648897aeeb13 |
| 0.50 | places365 | 5598ab950445b429b68f5755083c8cdf7964c4b7600c687a61c627e89c40ce96 |
| 0.50 | textures | 09e9bf03fc74998b285cf3aba6739d24dca5f21a6478a9bf45cd30ba4b17eebb |
| 0.50 | inaturalist | c17716d10e4918093987bb794ff2974947f2b4bbac271e24968a485fe66fbc46 |
| 0.50 | sun | 87d024b06cfe16c80601365b5f145f81033a359a4c21ac8c764032fb5dd29b80 |
| 0.50 | ssb_hard | 3f306b2dd74ea972a84c2afa9a8918f7a01c35733bc93b2abaf8a2c30b524b0c |
| 0.50 | ninco | dc2713956657400cf220d3a8a8e6bac03bb2f8a82e685faa4556a77e628bb1ca |

r 0.10 / 0.25 lists: `$VRDD_5080_ROOT/PACE_FINAL_EXPERIMENTS/05_unknown_ratio/lists/<rk>/<stream>.npz` (== P1 manifest);
r 0.50: `research_integration/port_5080/p1_samples/<stream>.npz`.

## Commands

```
source research_integration/port_5080/env_5080.sh
python -B -m research_integration.port_5080.pace_final.e5a_full_pace prepare   # list sha check, missing-sample lists, D1 lists
bash research_integration/port_5080/pace_e5a_dino.sh                         # DINO for 1980 missing + D1 samples (GPU, 2.5 min)
python -B -m research_integration.port_5080.pace_final.e5a_full_pace eval      # gates, rows, summary, cost, figure (CPU, ~25 min)
```

## Logs

- `logs/pace_e5a_dino.txt`, `logs/e5a_dino_{d1,r010,r025}_<stream>.log` (DINO inference, 2026-11-29 20:50-20:52, COMPLETE)
- `logs/e5a_full_pace_eval.txt` (eval, gates all PASS)

Large arrays (DINO npz) stay under `$VRDD_5080_ROOT/PACE_FINAL_EXPERIMENTS/05_unknown_ratio/dino_e5/`; no npz/pt committed.
