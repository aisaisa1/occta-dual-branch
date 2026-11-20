"""Atomic artifact IO and integrity helpers (no model/CUDA dependencies)."""
from __future__ import annotations

import atexit
import hashlib
import json
import os
import shutil
import tempfile
import threading
import time
from pathlib import Path

_HASH_LOCK = threading.Lock()
_HASH_MEMO: dict[tuple[str, int, int, int], str] = {}
_HASH_DISK: dict[str, dict] = {}
_HASH_CACHE_PATH: Path | None = None
_HASH_CACHE_LOADED = False
_HASH_CACHE_DIRTY = False
_DISK_READS = 0

# Bounded-memory streaming: exactly one working buffer is allocated per digest
# and reused for every read via readinto(). The read loop performs no allocation
# at all, so hashing a 700 MB checkpoint costs the same resident memory as
# hashing a 1 KB file and cannot raise MemoryError from per-chunk churn.
_HASH_CHUNK = 4 * 1024 * 1024
_HASH_MIN_CHUNK = 64 * 1024
# In-process memo / persisted cache are capped so a long A0+P1 session (180
# domains) can never grow these structures without bound.
_HASH_MEMO_MAX = 4096
_HASH_DISK_MAX = 8192
_CACHE_MAX_BYTES = 32 * 1024 * 1024
# Persist the verification cache in small batches instead of rewriting the whole
# document (and fsyncing) after every single digest.
_CACHE_FLUSH_EVERY = 8
_CACHE_FLUSH_SECONDS = 5.0
_CACHE_PENDING = 0
_CACHE_FLUSH_TS = 0.0


def configure_hash_cache(path) -> None:
    """Select the on-disk SHA256 verification cache (None disables persistence)."""
    global _HASH_CACHE_PATH, _HASH_CACHE_LOADED, _HASH_CACHE_DIRTY
    global _CACHE_PENDING, _CACHE_FLUSH_TS
    with _HASH_LOCK:
        _flush_cache_locked(force=True)  # never drop pending digests of the old cache
        _HASH_CACHE_PATH = None if path is None else Path(path)
        _HASH_CACHE_LOADED = False
        _HASH_CACHE_DIRTY = False
        _CACHE_PENDING = 0
        # The first digest recorded after a cache switch is flushed immediately.
        _CACHE_FLUSH_TS = 0.0
        _HASH_MEMO.clear()
        _HASH_DISK.clear()


def _cache_path() -> Path:
    global _HASH_CACHE_PATH
    if _HASH_CACHE_PATH is None:
        env = os.environ.get("DOCO_TABLE1_SHA256_CACHE")
        if env:
            _HASH_CACHE_PATH = Path(env)
        else:
            _HASH_CACHE_PATH = Path(tempfile.gettempdir()) / "doco_table1_sha256_cache.json"
    return _HASH_CACHE_PATH


def _load_cache_locked():
    global _HASH_CACHE_LOADED, _HASH_CACHE_DIRTY
    if _HASH_CACHE_LOADED:
        return
    _HASH_CACHE_LOADED = True
    try:
        path = _cache_path()
        # Bound the read: a pathologically large document is discarded instead
        # of being materialised whole in memory.
        if path.stat().st_size > _CACHE_MAX_BYTES:
            raise OSError("SHA256 cache document exceeds the size bound")
        payload = json.loads(path.read_text(encoding="utf-8"))
        entries = payload.get("entries", {})
        if isinstance(entries, dict):
            _HASH_DISK.update({k: v for k, v in entries.items() if isinstance(v, dict)})
        if len(_HASH_DISK) > _HASH_DISK_MAX:
            for stale in list(_HASH_DISK)[: len(_HASH_DISK) - _HASH_DISK_MAX]:
                _HASH_DISK.pop(stale, None)
    except (OSError, ValueError):
        _HASH_DISK.clear()
        _HASH_CACHE_DIRTY = False


def _flush_cache_locked(force: bool = False):
    global _HASH_CACHE_DIRTY, _CACHE_PENDING, _CACHE_FLUSH_TS
    if not _HASH_CACHE_DIRTY:
        return
    now = time.monotonic()
    due = _CACHE_PENDING >= _CACHE_FLUSH_EVERY or (now - _CACHE_FLUSH_TS) >= _CACHE_FLUSH_SECONDS
    if not force and not due:
        return
    try:
        path = _cache_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.name + f".tmp-{os.getpid()}")
        with temporary.open("w", encoding="utf-8") as handle:
            json.dump({"schema": "doco-sha256-cache-v1", "entries": _HASH_DISK}, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(str(temporary), str(path))
        _HASH_CACHE_DIRTY = False
        _CACHE_PENDING = 0
        _CACHE_FLUSH_TS = now
    except OSError:
        # A cache write failure must never fail the integrity check itself.
        # Back off so a read-only/full volume is not hammered, but stay dirty so
        # the exit hook retries.
        _CACHE_PENDING = 0
        _CACHE_FLUSH_TS = now


def flush_hash_cache() -> None:
    """Persist any pending digests (also registered at interpreter exit)."""
    with _HASH_LOCK:
        _flush_cache_locked(force=True)


def _allocate_buffer(size: int) -> bytearray:
    """Allocate the single reusable read buffer, degrading to smaller sizes."""
    attempt = int(size)
    while attempt >= _HASH_MIN_CHUNK:
        try:
            return bytearray(attempt)
        except MemoryError:
            attempt //= 2
    raise MemoryError("Unable to allocate a bounded SHA256 streaming buffer")


def _hash_from_disk(path: Path) -> str:
    global _DISK_READS
    _DISK_READS += 1
    digest = hashlib.sha256()
    buffer = _allocate_buffer(_HASH_CHUNK)
    view = memoryview(buffer)
    handle = path.open("rb")
    try:
        while True:
            count = handle.readinto(buffer)
            if not count:
                break
            digest.update(view[:count])
    finally:
        # Explicit close so the descriptor is released on every path, including
        # MemoryError/RuntimeError raised inside the read loop.
        handle.close()
    return digest.hexdigest()


def sha256_file(path) -> str:
    """SHA256 of a file, memoized by (path, size, mtime_ns, file index).

    The cache only records a digest that was computed from the exact bytes of a
    file whose identity metadata still matches; any rewrite, truncation, or
    replacement changes size/mtime/index and forces a fresh full read. The
    digest is still always compared against the recorded expected hash by the
    caller, so integrity checks are unchanged.

    A file is read at most once per process and at most once per identity across
    processes (persisted cache), so resume validation never re-reads an artifact
    whose bytes were already verified.
    """
    global _HASH_CACHE_DIRTY, _CACHE_PENDING
    target = Path(path)
    try:
        stat = target.stat()
    except OSError:
        return _hash_from_disk(target)  # let the real read raise the error
    key = (str(target), int(stat.st_size), int(stat.st_mtime_ns), int(getattr(stat, "st_ino", 0)))
    with _HASH_LOCK:
        cached = _HASH_MEMO.get(key)
        if cached is not None:
            return cached
        _load_cache_locked()
        entry = _HASH_DISK.get(str(target))
        if (
            isinstance(entry, dict)
            and entry.get("size") == key[1]
            and entry.get("mtime_ns") == key[2]
            and entry.get("ino") == key[3]
            and isinstance(entry.get("sha256"), str)
            and len(entry["sha256"]) == 64
        ):
            _HASH_MEMO[key] = entry["sha256"]
            return entry["sha256"]
    digest = _hash_from_disk(target)
    with _HASH_LOCK:
        if len(_HASH_MEMO) >= _HASH_MEMO_MAX:
            _HASH_MEMO.clear()
        _HASH_MEMO[key] = digest
        _HASH_DISK[str(target)] = {
            "size": key[1], "mtime_ns": key[2], "ino": key[3], "sha256": digest,
        }
        if len(_HASH_DISK) > _HASH_DISK_MAX:
            for stale in list(_HASH_DISK)[: len(_HASH_DISK) - _HASH_DISK_MAX]:
                _HASH_DISK.pop(stale, None)
        _HASH_CACHE_DIRTY = True
        _CACHE_PENDING += 1
        _flush_cache_locked()
    return digest


def hash_disk_reads() -> int:
    """Number of full-file reads performed by this process (test instrumentation)."""
    with _HASH_LOCK:
        return _DISK_READS


atexit.register(flush_hash_cache)


def _fsync(path: Path):
    # Windows can reject fsync through a read-only descriptor.
    with path.open("rb+") as handle:
        handle.flush()
        os.fsync(handle.fileno())


def atomic_bytes(path, payload: bytes):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp-{os.getpid()}")
    try:
        with temporary.open("wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(str(temporary), str(path))
    finally:
        if temporary.exists():
            temporary.unlink()


def atomic_json(path, value):
    atomic_bytes(path, (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8"))


def read_json(path):
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def require_free_space(path, required_bytes):
    path = Path(path)
    probe = path
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    free = shutil.disk_usage(probe).free
    if free < int(required_bytes):
        raise OSError(f"Insufficient free space at {probe}: {free} available, {required_bytes} required")
    return free


def atomic_torch_save(path, value):
    import torch
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp-{os.getpid()}")
    try:
        torch.save(value, str(temporary))
        _fsync(temporary)
        os.replace(str(temporary), str(path))
    finally:
        if temporary.exists():
            temporary.unlink()


def atomic_npz(path, **arrays):
    import numpy as np
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp-{os.getpid()}")
    try:
        with temporary.open("wb") as handle:
            np.savez_compressed(handle, **arrays)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(str(temporary), str(path))
    finally:
        if temporary.exists():
            temporary.unlink()
