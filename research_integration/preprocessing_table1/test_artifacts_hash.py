"""Focused tests: bounded-memory SHA256 streaming, hash caching, resume validation."""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
import tracemalloc
import unittest
from pathlib import Path
from unittest import mock

from . import artifacts
from .protocol import EXPECTED_SAMPLES
from .runtime import validate_domain_complete, write_domain_artifacts
from .test_runtime_io import _arrays, _metrics

PROTOCOL = "protocol"


class HashTestCase(unittest.TestCase):
    """Isolated hash state: every test gets its own persisted cache document."""

    def setUp(self):
        super().setUp()
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.cache_path = self.root / "sha256_cache.json"
        artifacts.configure_hash_cache(self.cache_path)
        self.addCleanup(artifacts.configure_hash_cache, None)


class StreamingHashTests(HashTestCase):
    def test_large_file_digest_matches_hashlib(self):
        data = os.urandom(16 * 1024 * 1024)
        target = self.root / "large.bin"
        target.write_bytes(data)
        expected = hashlib.sha256(data).hexdigest()
        before = artifacts.hash_disk_reads()
        self.assertEqual(artifacts._hash_from_disk(target), expected)
        self.assertEqual(artifacts.hash_disk_reads() - before, 1)
        self.assertEqual(artifacts.sha256_file(target), expected)

    def test_digest_is_independent_of_buffer_size(self):
        data = os.urandom(3 * 1024 * 1024 + 12345)
        target = self.root / "odd_size.bin"
        target.write_bytes(data)
        expected = hashlib.sha256(data).hexdigest()
        for chunk in (artifacts._HASH_MIN_CHUNK, 256 * 1024, 4 * 1024 * 1024):
            with mock.patch.object(artifacts, "_HASH_CHUNK", chunk):
                self.assertEqual(artifacts._hash_from_disk(target), expected, chunk)

    def test_peak_allocation_stays_bounded_on_large_file(self):
        data = os.urandom(32 * 1024 * 1024)
        expected = hashlib.sha256(data).hexdigest()
        target = self.root / "memory.bin"
        target.write_bytes(data)
        tracemalloc.start()
        try:
            digest = artifacts._hash_from_disk(target)
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        self.assertEqual(digest, expected)
        # A single reusable buffer: allocation must not scale with file size.
        self.assertLess(peak, 8 * 1024 * 1024)
        self.assertLess(peak, target.stat().st_size // 4)

    def test_buffer_allocation_degrades_instead_of_raising(self):
        real_bytearray = bytearray

        def pressured(size):
            if size > 1024 * 1024:
                raise MemoryError("simulated commit pressure")
            return real_bytearray(size)

        with mock.patch.object(artifacts, "bytearray", pressured, create=True):
            buffer = artifacts._allocate_buffer(artifacts._HASH_CHUNK)
        self.assertGreaterEqual(len(buffer), artifacts._HASH_MIN_CHUNK)
        self.assertLessEqual(len(buffer), 1024 * 1024)

        target = self.root / "degraded.bin"
        target.write_bytes(b"bounded" * 5000)
        expected = hashlib.sha256(target.read_bytes()).hexdigest()
        with mock.patch.object(artifacts, "bytearray", pressured, create=True):
            self.assertEqual(artifacts._hash_from_disk(target), expected)

    def test_file_handle_is_released_when_digest_fails(self):
        target = self.root / "handle.bin"
        target.write_bytes(b"payload" * 1000)

        class _Boom:
            def update(self, data):
                raise RuntimeError("digest boom")

            def hexdigest(self):
                return ""

        broken = mock.Mock()
        broken.sha256 = lambda: _Boom()
        with mock.patch.object(artifacts, "hashlib", broken):
            with self.assertRaisesRegex(RuntimeError, "digest boom"):
                artifacts._hash_from_disk(target)
        # Windows keeps a renamed/deleted file locked while a handle is open.
        moved = target.with_name("handle_moved.bin")
        os.replace(str(target), str(moved))
        self.assertTrue(moved.is_file())

    def test_missing_file_raises_without_leaking(self):
        with self.assertRaises(FileNotFoundError):
            artifacts.sha256_file(self.root / "absent.bin")


class HashCacheTests(HashTestCase):
    def test_repeated_hashing_reads_disk_once(self):
        target = self.root / "once.bin"
        target.write_bytes(os.urandom(1024 * 1024))
        before = artifacts.hash_disk_reads()
        first = artifacts.sha256_file(target)
        second = artifacts.sha256_file(target)
        self.assertEqual(first, second)
        self.assertEqual(artifacts.hash_disk_reads() - before, 1)

    def test_cache_document_schema_and_entry_identity(self):
        data = os.urandom(4096)
        target = self.root / "schema.bin"
        target.write_bytes(data)
        artifacts.sha256_file(target)
        artifacts.flush_hash_cache()
        self.assertTrue(self.cache_path.is_file())
        payload = json.loads(self.cache_path.read_text(encoding="utf-8"))
        self.assertEqual(payload["schema"], "doco-sha256-cache-v1")
        entry = payload["entries"][str(target)]
        self.assertEqual(entry["sha256"], hashlib.sha256(data).hexdigest())
        self.assertEqual(entry["size"], len(data))
        self.assertEqual(entry["mtime_ns"], target.stat().st_mtime_ns)
        self.assertEqual(entry["ino"], int(getattr(target.stat(), "st_ino", 0)))

    def test_persisted_cache_is_reused_without_rereading(self):
        data = os.urandom(2 * 1024 * 1024)
        target = self.root / "persist.bin"
        target.write_bytes(data)
        expected = hashlib.sha256(data).hexdigest()

        first = artifacts.hash_disk_reads()
        self.assertEqual(artifacts.sha256_file(target), expected)
        self.assertEqual(artifacts.hash_disk_reads() - first, 1)
        artifacts.flush_hash_cache()

        # Simulates a later resume process: memo cleared, cache reloaded.
        artifacts.configure_hash_cache(self.cache_path)
        second = artifacts.hash_disk_reads()
        self.assertEqual(artifacts.sha256_file(target), expected)
        self.assertEqual(artifacts.hash_disk_reads() - second, 0)

    def test_modified_file_invalidates_cached_digest(self):
        old = os.urandom(1024 * 1024)
        target = self.root / "mutable.bin"
        target.write_bytes(old)
        self.assertEqual(artifacts.sha256_file(target), hashlib.sha256(old).hexdigest())
        artifacts.flush_hash_cache()

        new = os.urandom(1024 * 1024 + 33)
        target.write_bytes(new)
        artifacts.configure_hash_cache(self.cache_path)
        before = artifacts.hash_disk_reads()
        self.assertEqual(artifacts.sha256_file(target), hashlib.sha256(new).hexdigest())
        self.assertEqual(artifacts.hash_disk_reads() - before, 1)

    def test_cache_never_grows_without_bound(self):
        original_max = artifacts._HASH_DISK_MAX
        artifacts._HASH_DISK_MAX = 4
        self.addCleanup(setattr, artifacts, "_HASH_DISK_MAX", original_max)
        try:
            for index in range(12):
                target = self.root / f"trim_{index}.bin"
                target.write_bytes(bytes([index]) * 512)
                artifacts.sha256_file(target)
        finally:
            self.assertLessEqual(len(artifacts._HASH_DISK), 4)
            artifacts._HASH_DISK_MAX = original_max


class ResumeValidationTests(HashTestCase):
    def _write_domain(self, root, index=0, corruption="gaussian_noise"):
        directory = Path(root) / "domains" / f"{index:02d}_{corruption}"
        state = Path(root) / f"_state_{index}.pt.tmp"
        state.write_bytes(b"boundary-state-payload" * 64)
        write_domain_artifacts(
            directory, _metrics(corruption=corruption),
            _arrays([f"p{i}" for i in range(EXPECTED_SAMPLES)]), {}, state,
            PROTOCOL, "A0", "places365", index, corruption,
        )
        state.unlink(missing_ok=True)
        return directory

    def test_resume_validation_accepts_intact_domain(self):
        with tempfile.TemporaryDirectory() as root:
            directory = self._write_domain(root)
            ok, detail = validate_domain_complete(directory, 0, "gaussian_noise", PROTOCOL)
            self.assertTrue(ok, detail)

    def test_resume_validation_reuses_cache_and_still_detects_tampering(self):
        with tempfile.TemporaryDirectory() as root:
            directory = self._write_domain(root)
            ok, detail = validate_domain_complete(directory, 0, "gaussian_noise", PROTOCOL)
            self.assertTrue(ok, detail)
            artifacts.flush_hash_cache()

            # Simulated restart: no memo, persisted cache only.
            artifacts.configure_hash_cache(self.cache_path)
            before = artifacts.hash_disk_reads()
            ok, detail = validate_domain_complete(directory, 0, "gaussian_noise", PROTOCOL)
            self.assertTrue(ok, detail)
            self.assertEqual(artifacts.hash_disk_reads(), before, "resume re-read an artifact")

            with (directory / "boundary_state.pt").open("ab") as handle:
                handle.write(b"tamper")
            ok, detail = validate_domain_complete(directory, 0, "gaussian_noise", PROTOCOL)
            self.assertFalse(ok)
            self.assertIn("hash mismatch boundary_state.pt", detail)

    def test_resume_validation_rejects_protocol_hash_change(self):
        with tempfile.TemporaryDirectory() as root:
            directory = self._write_domain(root)
            ok, detail = validate_domain_complete(directory, 0, "gaussian_noise", "other-protocol")
            self.assertFalse(ok)
            self.assertIn("protocol hash mismatch", detail)

    def test_resume_validation_rejects_wrong_index(self):
        with tempfile.TemporaryDirectory() as root:
            directory = self._write_domain(root, index=0, corruption="gaussian_noise")
            ok, detail = validate_domain_complete(directory, 1, "gaussian_noise", PROTOCOL)
            self.assertFalse(ok)
            self.assertIn("index/corruption mismatch", detail)


if __name__ == "__main__":
    unittest.main()
