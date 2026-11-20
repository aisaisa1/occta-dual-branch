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


SOURCE_STATS = HERE / "source_stats_3060.pt"
SOURCE_STD_HASH = "d02947c73d0f"  # prefixes of INITIAL_STATE runtime_contract source_std_hash / source_mean_hash (all 6 streams)
SOURCE_MEAN_HASH = "3a9583545dd8"


def install_source_stats():
    """PROTOCOL_PARITY_5080 amendment A1: use the 3060 DOCO source statistics instead of re-sampling them.

    DOCO.obtain_src_stat draws 300 ImageNet-train images with DataLoader(shuffle=True) from the global torch RNG. The
    permutation differs between torch 2.0.1 and 2.11 for the same seed, so the 5080 would select different source
    images (smoke 2026-11-20: source_std/mean hashes differ, everything else equal). The 3060 tensors (identical for
    all 6 streams, taken from the P1 boundary state) are loaded instead. The two global-RNG draws that the native
    DataLoader iteration makes (base seed + RandomSampler seed) are reproduced, so later RNG use is unchanged.
    """
    import torch
    from method import doco as D  # imagenet/ is on sys.path once the archived runtime is installed

    st = torch.load(SOURCE_STATS, map_location="cpu", weights_only=False)

    def th(t):
        return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()

    if not (th(st["std"]).startswith(SOURCE_STD_HASH) and th(st["mean"]).startswith(SOURCE_MEAN_HASH)):
        raise RuntimeError("source_stats_3060.pt hash mismatch")

    def obtain_src_stat(self, data_path, num_samples=300):
        if int(num_samples) != 300:
            raise RuntimeError(f"transported source stats are for 300 samples, got {num_samples}")
        torch.empty((), dtype=torch.int64).random_()  # DataLoader iterator base seed
        torch.empty((), dtype=torch.int64).random_()  # RandomSampler seed
        dev = next(self.model.parameters()).device
        self.train_info = (st["std"].to(dev), st["mean"].to(dev))

    D.DOCO.obtain_src_stat = obtain_src_stat
    return {"source_stats": str(SOURCE_STATS), "std_hash": th(st["std"]), "mean_hash": th(st["mean"])}


def write_json(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=1, default=str), encoding="utf-8")
