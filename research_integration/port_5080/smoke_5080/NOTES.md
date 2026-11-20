# 5080 smoke runs (2026-11-20), Places365 domain 00 `gaussian_noise`, DOCO+P1 seed 1

Raw logs are gitignored (`*.log`, `logs/`). Copies are kept here as `.txt`, with tqdm progress lines removed (no other
change). No code was changed.

| Run | Output root | INITIAL_STATE vs 3060 | ACC 3060 → 5080 | AUROC-energy 3060 → 5080 | pred / route agreement | runtime | peak VRAM (harness / nvidia-smi total) |
|---|---|---|---|---|---|---|---|
| smoke (before A1) | `/media/aisya/Data/DOCO_5080/SMOKE` | prompt equal; source mean/std **differ** | 62.86 → 60.82 (−2.04) | 71.41 → 72.39 (+0.98) | 0.6140 / 0.8578 | 84.3 s | 3930 / 6323 MiB |
| smoke A1 | `/media/aisya/Data/DOCO_5080/SMOKE_A1` | prompt, source mean, source std **all equal** | 62.86 → 61.82 (−1.04) | 71.41 → 73.28 (+1.87) | 0.6234 / 0.8668 | 88.5 s | 3696 / 5537 MiB |

3060 reference for this domain: 278.5 s, 4277 MiB. nvidia-smi totals include about 715 MiB used by the desktop.

## decode_check (CPU, `python -B -m research_integration.port_5080.decode_check`)
`equal_counts`:

| Set | file_sha256 | RGB | tensor | n |
|---|---|---|---|---|
| eval | 35 | 0 | 0 | 64 |
| source | 16 | – | 6 | 16 |

The 64 eval files of batch 0, split by dataset:
- all 35 ImageNet-C files are byte-identical to the 3060;
- all 29 PLACES365-C files differ.

On the 5080, PLACES365-C was regenerated locally on 2026-11-19/20 (`~/DOCO/recovery/DOCO_RECOVERY_LOG.md`,
`doco_repair.py generate`, with random corruption noise). Even the byte-identical ImageNet-C files decode to different
RGB (Pillow 8.4.0 on Windows vs. Linux). Both causes are recorded in Amendment A2 of `strong_method/PROTOCOL_PARITY_5080.md`.
