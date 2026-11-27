"""E10 S1 wrapper around run_sm_linux: same domain rebinding as build_p1_e10.py (protocol / runtime CORRUPTIONS, FROZEN_CONFIG,
geo_lib.DOMAINS = reversed official order), so the harness config identity equals the cache INITIAL_STATE and domain index i
is the i-th domain of S1. Frozen files unchanged. VRDD_P1_ROOT / VRDD_WORK_ROOT must point to the E10 roots.
  python -B -m research_integration.port_5080.pace_final.run_sm_e10 --stream places365 --run PO_LR --domain-index 0
"""
from __future__ import annotations

import argparse

ap = argparse.ArgumentParser()
ap.add_argument("--stream", required=True)
ap.add_argument("--run", required=True)
ap.add_argument("--domain-index", type=int, required=True)
ap.add_argument("--batches", type=int)
ap.add_argument("--tag", default="main")
ap.add_argument("--seed", type=int, default=1)
a = ap.parse_args()

from research_integration.port_5080.pace_final import build_p1_e10 as BE  # noqa: E402
from research_integration.port_5080 import run_sm_linux as L  # noqa: E402

if L.S.rt is not BE.rt:
    raise SystemExit("harness runtime module differs from the E10 builder runtime")
INFO = BE.rebind(L.S.G)
if a.run not in L.S.ARMS:
    raise SystemExit(f"unknown arm {a.run}")
L.install(a.stream)
if tuple(L.S.G.DOMAINS) != BE.S1:
    raise SystemExit("geo_lib.DOMAINS not rebound to S1 after install")
print({"e10": INFO["order"], "domain": BE.S1[a.domain_index]}, flush=True)
L.S.run(a.run, a.domain_index, a.batches, a.tag, a.seed)
