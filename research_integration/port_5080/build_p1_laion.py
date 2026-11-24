"""Build the 5080 LAION-C P1 cache (DOCO+P1, seed 1) = build_p1.py with the LAION patch (PROTOCOL_LAION.md, amendment L1).

Identical code path to the 3060 LAION cache: laion_c/patch.py installs the SHA-pinned archived runtime and rebinds the
benchmark constants (6 corruptions, intensity 3, ID_BENCHMARK laion_c, protocol doco-table1-laion-p1-v1) in memory; then
build_p1.main replays the recorded 3060 LAION sample lists (p1_samples/laion_<stream>.npz) in the recorded order, with the
3060 LAION metrics as the sample-ID hash gate (laion_ref/P1). Transported DOCO source statistics (amendment A1) as for IN-C.
  python -B -m research_integration.port_5080.build_p1_laion --stream places365 --output-root $VRDD_5080_ROOT/LAION_P1 --resume
Writes <output-root>/P1/<stream>/... and <output-root>/P1_5080_MANIFEST_<stream>.json.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from research_integration.laion_c import patch as LPATCH  # noqa: E402  (must precede build_p1: archived runtime + LAION constants)
from research_integration.port_5080 import laion_linux as LL  # noqa: E402

LL.use_laion_prefix()
from research_integration.port_5080 import build_p1 as B  # noqa: E402
import numpy as np  # noqa: E402

if tuple(B.rt.CORRUPTIONS) != tuple(LL.CORR) or B.rt.SEVERITY != 3 or B.rt.PROTOCOL_VERSION != LPATCH.PROTOCOL_VERSION:
    raise SystemExit("LAION patch not active in the archived runtime")
B.REF = LL.HERE / "laion_ref" / "P1"


def load_lists(stream):
    z = np.load(LL.list_path(stream), allow_pickle=False)
    out = {}
    for i, c in enumerate(B.rt.CORRUPTIONS):
        k = f"{i:02d}_{c}"
        out[c] = {"key": k, "paths": z[f"{k}__paths"].tolist(), "labels": z[f"{k}__labels"], "batch_idx": z[f"{k}__batch_idx"]}
    return out


B.load_lists = load_lists

if __name__ == "__main__":
    B.main()
