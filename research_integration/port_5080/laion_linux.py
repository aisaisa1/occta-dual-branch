"""LAION-C (Table 2) on the 5080: shared helpers. In-memory only; no hash-pinned file is edited.

The 3060 LAION cache records its sample IDs under the data root E:\\DOCO (PROTOCOL_LAION amendment L3), not D:\\datasets\\DOCO.
`use_laion_prefix()` makes linux_paths.to_linux map that prefix to VRDD_DATA_ROOT (same case-insensitive resolution), so the
canonical 3060 strings stay the sample IDs (path hashes = 3060 sample_id_sha256) and only the opened file is Linux.
Roots (env, all on the writable disk, never /mnt/data_recovery):
  VRDD_LAION_P1_ROOT    <out>/P1 of build_p1_laion   (default $VRDD_5080_ROOT/LAION_P1/P1)
  VRDD_LAION_WORK_ROOT  harness runs                 (default $VRDD_5080_ROOT/work_laion)
"""
from __future__ import annotations

import os
from pathlib import Path

from research_integration.port_5080 import linux_paths as LP

HERE = Path(__file__).resolve().parent
LAION_PREFIX = "E:\\DOCO"
ST = ["places365", "textures", "inaturalist", "sun", "ssb_hard", "ninco"]
CORR = ["mosaic", "vertical_lines", "glitched", "luminance", "geometric_shapes", "sticker"]
TAGS = {1: "L_main", 2: "seed2_laion", 3: "seed3_laion"}  # same tags as the 3060 LAION runs


def use_laion_prefix():
    LP.CANONICAL_PREFIX = LAION_PREFIX
    LP._resolve_dir.cache_clear()
    return LAION_PREFIX


def list_path(stream):
    return HERE / "p1_samples" / f"laion_{stream}.npz"


def roots():
    base = os.environ.get("VRDD_5080_ROOT", "")
    p1 = Path(os.environ.get("VRDD_LAION_P1_ROOT") or (Path(base) / "LAION_P1" / "P1"))
    work = Path(os.environ.get("VRDD_LAION_WORK_ROOT") or (Path(base) / "work_laion"))
    for p in (p1, work):
        if str(p).startswith("/mnt/data_recovery"):
            raise SystemExit(f"LAION root on the read-only SSD: {p}")
    return p1, work
