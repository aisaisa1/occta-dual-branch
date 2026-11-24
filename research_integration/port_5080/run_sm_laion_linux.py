"""Run the frozen SM harness (run_sm8.py) on a LAION-C stream on Linux = laion_c/run_sm_laion.py (3060) + run_sm_linux.install.

Order as on the 3060: laion_c/sm_patch (archived runtime, LAION constants, G.DOMAINS = 6 LAION corruptions, amendments L1-L3)
is imported before the harness module; then run_sm_linux.install maps paths to Linux, uses the 5080 LAION P1 cache
(VRDD_P1_ROOT) as the reference and keeps every per-batch parity gate of run_sm8. Tags as on the 3060: L_main (seed 1),
seed2_laion, seed3_laion. VRDD_P1_ROOT / VRDD_WORK_ROOT must point to the LAION roots (run_stream_laion.sh sets them).
  python -B -m research_integration.port_5080.run_sm_laion_linux --stream places365 --run PO_LR --seed 1 --tag L_main --domain-index 0
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from research_integration.port_5080 import laion_linux as LL  # noqa: E402

_p1, _work = LL.roots()
if Path(os.environ["VRDD_P1_ROOT"]) != _p1 or Path(os.environ["VRDD_WORK_ROOT"]) != _work:
    raise SystemExit(f"VRDD_P1_ROOT/VRDD_WORK_ROOT must be the LAION roots {_p1} / {_work} (use run_stream_laion.sh)")
from research_integration.laion_c import sm_patch  # noqa: E402,F401  (before the harness module, as on the 3060)
LL.use_laion_prefix()
from research_integration.port_5080 import run_sm_linux as L  # noqa: E402

if tuple(L.S.G.DOMAINS) != tuple(LL.CORR) or L.S.rt.SEVERITY != 3:
    raise SystemExit("LAION sm_patch not active")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", choices=L.S.ARMS, required=True)
    ap.add_argument("--domain-index", type=int, required=True)
    ap.add_argument("--batches", type=int)
    ap.add_argument("--tag", default="L_main")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--stream", default="places365", choices=L.RA.STREAMS)
    a = ap.parse_args()
    L.install(a.stream)
    L.S.run(a.run, a.domain_index, a.batches, a.tag, a.seed)
