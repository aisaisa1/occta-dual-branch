"""Run the frozen VRDD harness (strong_method/run_sm8.py) on Linux against the 5080 P1 cache.

In-memory patches only (no hash-pinned file is edited):
- Windows path constants -> env roots (linux_paths.py); images opened via linux_paths.to_linux, sample IDs unchanged.
- verify(): every code/harness/checkpoint pin of GEO-FC and GEO-ADD is checked exactly as on the 3060. The 3060 P1
  reference hashes are replaced by the 5080 P1 manifest written by build_p1.py (the 5080 cache is the reference here).
- The per-batch bitwise parity gates of run_sm8 (A0 seed 1 every batch; every arm's batch 0) are unchanged and now
  compare against the 5080 cache, i.e. they test 5080 self-consistency.

Usage (repo root):
  python -B -m research_integration.port_5080.run_sm_linux --stream places365 --run A0 --seed 1 --tag main --domain-index 0
Same arguments as run_sm8.py. Runs are written to $VRDD_WORK_ROOT/DOCO_SM/runs/<tag>/<stream>/<arm>/.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from research_integration.port_5080 import linux_paths as LP  # noqa: E402

P1ROOT = LP.env_path("VRDD_P1_ROOT")
WORK = LP.env_path("VRDD_WORK_ROOT")

from research_integration.geo_full_continual import run_geo as R  # noqa: E402  (installs archived runtime)
from research_integration.geo_add import run_add as RA  # noqa: E402
from research_integration.geo_full_table1 import run_table1 as T1  # noqa: E402
from research_integration.hguc_e0 import run_e0, update_e0  # noqa: E402
from research_integration.e0028_compat import integrity, stream_start  # noqa: E402
import importlib  # noqa: E402
# VRDD_HARNESS selects the frozen harness module: run_sm8 (default), run_sm10 (PROTOCOL_SM10, arm PO_LR_EG), run_xd (PROTOCOL_DB1_E3, arms PO_LR_XD05/PO_LR_XD10) or run_dcp (AUDIT_DCP.md, DCP arms)
HARNESS = os.environ.get("VRDD_HARNESS", "run_sm8")
if HARNESS not in ("run_sm8", "run_sm10", "run_xd", "run_dcp", "run_sm11", "run_lrf", "run_e8", "run_sm12", "run_sm14"):  # run_sm11: PROTOCOL_SM11 (PO_LR_LN3/LN4); run_lrf: A2 (PART4); run_e8: PACE E8 B1; run_sm12: PROTOCOL_SM12_MLLATE (PO_LR_MLL3/MLL2); run_sm14: PROTOCOL_SM14_DACL (PO_LR_DACL*_ALL)
    raise SystemExit(f"unknown VRDD_HARNESS {HARNESS}")
S = importlib.import_module(f"research_integration.strong_method.{HARNESS}")  # module import: __main__ block not run

sha = R.sha


def linux_use_p1_image_root(e0, paths, recorded_sample_id_sha256, paths_hash):
    """Same checks as integrity.use_p1_image_root, with the Linux file mapping instead of the identity on D:\\."""
    e0.DATA = LP.DATA_ROOT
    registered = [str(p) for p in paths[: integrity.N_REGISTERED_BATCHES * 64]]
    missing = [p for p in registered if not LP.to_linux(p).is_file()]
    if missing:
        raise RuntimeError(f"{len(missing)} registered images missing, first {missing[0]} -> {LP.to_linux(missing[0])}")
    if paths_hash([str(p) for p in paths]) != recorded_sample_id_sha256:
        raise RuntimeError("cached path list does not hash to P1 sample_id_sha256")
    return {"image_root": str(LP.DATA_ROOT), "smoke_dir": str(LP.SMOKE_DIR), "registered_images_present": len(registered),
            "sample_id_sha256": recorded_sample_id_sha256, "platform": "linux-5080"}


def linux_verify(full=False):
    fc = json.loads((R.HERE / "FREEZE.json").read_text(encoding="utf-8"))
    bad = [f for f, h in fc["own"].items() if sha(R.HERE / f) != h]
    bad += [f for f, h in fc["harness"].items() if sha(R.REPO / f) != h]
    bad += [k for k in ("checkpoint", "shared_runtime") if sha(R.PINS[k][0]) != fc["pins"][k]]
    if sha(LP.POOL) != fc["pins"]["source_bank"]:
        bad.append("source_bank")
    ga = json.loads((RA.HERE / "FREEZE.json").read_text(encoding="utf-8"))
    bad += [f for f, h in ga["own"].items() if sha(RA.HERE / f) != h]
    bad += [f for f, h in ga["t1_code"].items() if sha(R.REPO / "research_integration/geo_full_table1" / f) != h]
    bad += [f for f, h in ga["geofc_frozen_code"].items() if sha(R.REPO / "research_integration/geo_full_continual" / f) != h]
    bad += [k for k, h in ga["references"].items()
            if not k.startswith("P1/") and not k.endswith(("samples.npz", "outputs.npz", "boundary_state.pt"))
            and sha(R.REPO / k) != h]
    man_path = P1ROOT.parent / f"P1_5080_MANIFEST_{S.STREAM}.json"
    if not man_path.is_file():
        bad.append(f"missing {man_path}")
    else:
        man = json.loads(man_path.read_text(encoding="utf-8"))
        if man.get("smoke_domains") or (man.get("result") or {}).get("status") != "COMPLETE":
            bad.append("5080 P1 manifest is a smoke/incomplete build")
        bad += [k for k, h in man["sha256"].items() if sha(P1ROOT / k) != h]
    if bad:
        raise S.GateFailure(f"hash mismatch: {bad[:10]} (+{max(0, len(bad) - 10)})")
    return ga


def install(stream):
    LP.check_pool()
    LP.install_source_stats()  # PROTOCOL_PARITY_5080 amendment A1
    R.P1 = P1ROOT / "places365"
    R.POOL = LP.POOL
    R.PINS["source_bank"] = (LP.POOL, R.PINS["source_bank"][1])
    R.PINS["p1_initial_state"] = (R.P1 / "INITIAL_STATE.json", None)
    T1.P1ROOT = RA.P1ROOT = P1ROOT
    run_e0.DATA = update_e0.DATA = LP.DATA_ROOT
    run_e0.CACHE = update_e0.CACHE = P1ROOT
    update_e0.translated = LP.to_linux
    stream_start.P1_DATA_DIR = str(LP.DATA_ROOT)
    integrity.P1_ROOT = LP.DATA_ROOT
    integrity.use_p1_image_root = linux_use_p1_image_root
    RA.verify = linux_verify
    S.P1ROOT = P1ROOT
    S.STREAM = stream
    S.P1 = P1ROOT / stream
    S.RUNS = WORK / "DOCO_SM" / "runs"
    S.SRC_ML = WORK / "DOCO_SM" / "src_stats_ml.pt"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", choices=S.ARMS, required=True)
    ap.add_argument("--domain-index", type=int, required=True)
    ap.add_argument("--batches", type=int)
    ap.add_argument("--tag", default="main")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--stream", default="places365", choices=RA.STREAMS)
    a = ap.parse_args()
    install(a.stream)
    S.run(a.run, a.domain_index, a.batches, a.tag, a.seed)
