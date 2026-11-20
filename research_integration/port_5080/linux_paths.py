"""Linux (RTX 5080) path layer for the VRDD harness. In-memory patches only; no hash-pinned file is edited.

Sample identities stay the canonical 3060 strings (``D:\\datasets\\DOCO\\...``): path-order hashes, P1 sample IDs and
the harness's own ``translated()`` contract all use them. Only the *file that is opened* is mapped to Linux.

Environment variables (all required unless a default is given):
  VRDD_DATA_ROOT   Linux dataset root that contains ImageNet/, ImageNet-C/, PLACES365-C/, ...
  VRDD_P1_ROOT     5080 P1 cache root: the directory that contains <stream>/INITIAL_STATE.json (i.e. <out>/P1)
  VRDD_WORK_ROOT   writable root for harness runs and source statistics (holds DOCO_SM/runs, DOCO_SM/src_stats_*.pt)
  VRDD_POOL        native_source_prototype.npy (default: research_integration/port_5080/native_source_prototype.npy)
  VRDD_SMOKE_DIR   folder with smoke_0000..0063.JPEG (default: research_integration/port_5080/places365_smoke)
"""
from __future__ import annotations

import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
CANONICAL_PREFIX = "D:\\datasets\\DOCO"
POOL_SHA256 = "90bec09fa7f633e43a06c2f2483f68197a2a80e4b4840d25df5c94e4ecd5c640"


def env_path(name, default=None):
    value = os.environ.get(name)
    if value is None:
        if default is None:
            raise RuntimeError(f"environment variable {name} is required (see port_5080/linux_paths.py)")
        return Path(default)
    return Path(value)


DATA_ROOT = env_path("VRDD_DATA_ROOT")
SMOKE_DIR = env_path("VRDD_SMOKE_DIR", HERE / "places365_smoke")
POOL = env_path("VRDD_POOL", HERE / "native_source_prototype.npy")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@lru_cache(maxsize=None)
def _resolve_dir(parent: str, name: str) -> str:
    """Exact child if present, else a unique case-insensitive match (Windows paths are case-insensitive)."""
    p = Path(parent)
    if (p / name).exists():
        return name
    hits = [c.name for c in p.iterdir() if c.name.lower() == name.lower()] if p.is_dir() else []
    if len(hits) != 1:
        raise FileNotFoundError(f"cannot resolve {name!r} under {parent} (candidates {hits})")
    return hits[0]


def to_linux(canonical) -> Path:
    """Map one canonical 3060 sample string to the file to open on this machine."""
    s = str(canonical)
    if not s.startswith(CANONICAL_PREFIX):
        raise RuntimeError(f"cached path has unexpected root: {s}")
    rel = s[len(CANONICAL_PREFIX):].lstrip("\\/").replace("\\", "/")
    parts = rel.split("/")
    if parts[-1].startswith("smoke_"):  # 3060-only contamination of PLACES365-C/gaussian_noise/5 (see DOCO_PROTOCOL_AUDIT C2)
        f = SMOKE_DIR / parts[-1]
        if not f.is_file():
            raise FileNotFoundError(f)
        return f
    cur = str(DATA_ROOT)
    for part in parts:
        cur = str(Path(cur) / _resolve_dir(cur, part))
    return Path(cur)


def check_pool():
    if sha256(POOL) != POOL_SHA256:
        raise RuntimeError(f"source bank hash mismatch: {POOL}")
    return POOL


def write_json(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=1, default=str), encoding="utf-8")
