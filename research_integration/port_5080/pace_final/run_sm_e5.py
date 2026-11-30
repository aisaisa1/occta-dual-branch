"""E5A wrapper around run_sm_linux (as run_sm_closed.py for Part 1): the SM harness rebuilds the stream-start model through
rt.load_native_config and compares its config identity with the cache INITIAL_STATE, so this process applies the identical
runtime patch as build_p1_e5.py (NUM_OOD 555 / 1666 / 5000 / 5000, NUM_EX 1666 / 555 for r075 / r090, sample / batch counts). run_sm8.run takes nb = len(labels) // 64 from the
cached list (86 / 104 batches). Frozen files unchanged. VRDD_P1_ROOT / VRDD_WORK_ROOT must point to the E5 roots.
  VRDD_P1_ROOT=<e5 root>/r010/P1 VRDD_WORK_ROOT=<e5 work>/r010 \
  python -B -m research_integration.port_5080.pace_final.run_sm_e5 --ratio r010 --stream places365 --run PO_LR --domain-index 0
"""
from __future__ import annotations

import argparse

ap = argparse.ArgumentParser()
ap.add_argument("--ratio", required=True, choices=["r010", "r025", "r075", "r090"])
ap.add_argument("--stream", required=True)
ap.add_argument("--run", required=True)
ap.add_argument("--domain-index", type=int, required=True)
ap.add_argument("--batches", type=int)
ap.add_argument("--tag", default="main")
ap.add_argument("--seed", type=int, default=1)
a = ap.parse_args()

from research_integration.port_5080.pace_final import build_p1_e5 as BE  # noqa: E402
from research_integration.port_5080 import run_sm_linux as L  # noqa: E402

PATCH = BE.patch_runtime(a.ratio, a.stream)
if L.S.rt is not BE.rt:
    raise SystemExit("harness runtime module differs from the E5 builder runtime")
if a.run not in L.S.ARMS:
    raise SystemExit(f"unknown arm {a.run}")
L.install(a.stream)
print({"e5_patch": PATCH["patched"], "ratio": a.ratio, "samples": PATCH["samples"]}, flush=True)
L.S.run(a.run, a.domain_index, a.batches, a.tag, a.seed)
