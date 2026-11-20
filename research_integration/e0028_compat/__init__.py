"""E0028-only compatibility layer (engineering recovery, 2026-11-14).

The shared research_integration/preprocessing_table1/runtime.py was replaced at 2026-11-14 12:11 by another process.
This package NEVER modifies that file. Inside an E0028 process only, `install_runtime()` registers the archived
6 Nov runtime source with one repair (`_runtime_compat_20261114.py`, SHA-pinned; F0011: saved prompt statistics restored on CPU) under the module name
`research_integration.preprocessing_table1.runtime`, before anything imports it. Sibling modules (artifacts, protocol,
path_util) are the shared files, SHA-pinned to the versions present when E0021/E0024 ran.

Equivalence evidence (see E0028_COMPAT_REPORT.md): every runtime function on the E0028 code path is bytecode-identical
to the 8 Nov compiled runtime that preceded the overwrite, after the F0011 repair also `load_boundary_state` (opcode-identical incl. nested code objects), except
`validate_runtime_contract` (TRANSFORM_SPEC[arm] vs TRANSFORM_SPEC[transform_arm(arm)]; identical for arm 'P1').
"""
import hashlib
import importlib.util
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
SHARED_PKG = "research_integration.preprocessing_table1"
NAME = SHARED_PKG + ".runtime"
ARCHIVE = HERE / "_runtime_compat_20261114.py"  # archive 6 Nov (8a56efef, kept verbatim alongside) + F0011 CPU-restore fix
ARCHIVE_SHA256 = "d9f15e4a381721bf783e3b9109675244885a9f4a9c1bc3208d03d5a0866dc37a"
SIBLING_SHA256 = {
    "__init__.py": "5f74f88545f5b4eaef700b9546c5fb5d795e97400dd28e73dab3e110b980e993",
    "protocol.py": "8486ffd705b6fe8aff6b3b018e230bcfc9973804a78f9fa3723245ebadda9957",
    "path_util.py": "abe5b24a002028d442ab8bdfb514ae65d4f178bad333b0da7b158adbb57782b0",
    "artifacts.py": "ba4b16df800b0a2d47ce1f22af4a9e32b375676cc862d0bbbd1458cc26252312",
}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def install_runtime():
    """Register the archived runtime for this process. Idempotent; refuses if the shared one was already imported."""
    current = sys.modules.get(NAME)
    if current is not None:
        if getattr(current, "__e0028_compat__", False):
            return current
        raise RuntimeError(f"{NAME} was imported before the E0028 compat layer; refusing to mix versions")
    if sha256(ARCHIVE) != ARCHIVE_SHA256:
        raise RuntimeError("archived runtime SHA256 mismatch")
    pkg_dir = REPO / "research_integration" / "preprocessing_table1"
    for name, expected in SIBLING_SHA256.items():
        if sha256(pkg_dir / name) != expected:
            raise RuntimeError(f"shared sibling {name} changed since E0021/E0024; refusing")
    package = importlib.import_module(SHARED_PKG)
    spec = importlib.util.spec_from_file_location(NAME, ARCHIVE)
    module = importlib.util.module_from_spec(spec)
    module.__e0028_compat__ = True
    sys.modules[NAME] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        del sys.modules[NAME]
        raise
    if module.REPO_ROOT != REPO or module.IMAGENET_ROOT != REPO / "imagenet":
        del sys.modules[NAME]
        raise RuntimeError(f"archived runtime resolved REPO_ROOT={module.REPO_ROOT}, expected {REPO}")
    package.runtime = module
    return module
