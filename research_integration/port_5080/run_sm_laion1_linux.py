"""Run the frozen SM harness on a LAION-C intensity-1 stream on Linux (SM15 stage 2, amendment A15-L1).

= run_sm_laion_linux.py with laion_c/sm_patch_i1 (intensity 3 -> 1 and protocol doco-table1-laion-p1-v1-i1, in memory)
instead of laion_c/sm_patch. The harness module (VRDD_HARNESS: run_sm8 default, run_sm12 for PO_LR_MLL2) and every per-batch
parity gate are unchanged; the reference is the 5080 intensity-1 P1 cache (VRDD_P1_ROOT). Tags: L1_main (seed 1),
seed2_laion1, seed3_laion1. run_stream_laion1.sh sets VRDD_P1_ROOT / VRDD_WORK_ROOT to the intensity-1 roots.
  python -B -m research_integration.port_5080.run_sm_laion1_linux --stream places365 --run PO_LR --seed 1 --tag L1_main --domain-index 0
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

_base = Path(os.environ.get("VRDD_5080_ROOT", ""))
_p1, _work = _base / "LAION1_P1" / "P1", _base / "work_laion1"
if Path(os.environ["VRDD_P1_ROOT"]) != _p1 or Path(os.environ["VRDD_WORK_ROOT"]) != _work:
    raise SystemExit(f"VRDD_P1_ROOT/VRDD_WORK_ROOT must be the intensity-1 roots {_p1} / {_work} (use run_stream_laion1.sh)")
from research_integration.laion_c import sm_patch_i1  # noqa: E402  (before the harness module)
LL.use_laion_prefix()
from research_integration.port_5080 import run_sm_linux as L  # noqa: E402

if tuple(L.S.G.DOMAINS) != tuple(LL.CORR) or L.S.rt.SEVERITY != 1 or L.S.rt.PROTOCOL_VERSION != sm_patch_i1.PROTOCOL_VERSION:
    raise SystemExit("LAION intensity-1 sm_patch not active")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", choices=L.S.ARMS, required=True)
    ap.add_argument("--domain-index", type=int, required=True)
    ap.add_argument("--batches", type=int)
    ap.add_argument("--tag", default="L1_main")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--stream", default="places365", choices=L.RA.STREAMS)
    a = ap.parse_args()
    L.install(a.stream)
    L.S.run(a.run, a.domain_index, a.batches, a.tag, a.seed)
