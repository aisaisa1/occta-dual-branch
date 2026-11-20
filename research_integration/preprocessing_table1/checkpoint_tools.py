"""Offline conversion and validation for versioned Table 1 boundary states."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .artifacts import atomic_torch_save, sha256_file
from .protocol import PROTOCOL_VERSION


def _equal(left, right):
    if torch.is_tensor(left) or torch.is_tensor(right):
        return torch.is_tensor(left) and torch.is_tensor(right) and torch.equal(left, right)
    if isinstance(left, np.ndarray) or isinstance(right, np.ndarray):
        return isinstance(left, np.ndarray) and isinstance(right, np.ndarray) and np.array_equal(left, right)
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_equal(left[key], right[key]) for key in left)
    if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
        return len(left) == len(right) and all(_equal(a, b) for a, b in zip(left, right))
    return left == right


def compact_legacy_payload(legacy, checkpoint_sha256, initial_state_sha256, legacy_sha256):
    if legacy.get("schema") != "doco-table1-boundary-v1":
        raise RuntimeError("Only doco-table1-boundary-v1 can be converted")
    if legacy.get("protocol_version") != PROTOCOL_VERSION:
        raise RuntimeError("Legacy checkpoint protocol version mismatch")
    meta = dict(legacy.get("meta", {}))
    if meta.get("initial_state_sha256") != initial_state_sha256:
        raise RuntimeError("Legacy checkpoint initial-state identity mismatch")
    current = legacy.get("model", {})
    initial = legacy.get("initial_model_state", {})
    prompt_key = "model.prompts"
    if prompt_key not in current or "prompts" not in initial:
        raise RuntimeError("Legacy checkpoint prompt state is missing")
    immutable_count = 0
    for key, value in current.items():
        if key == prompt_key:
            continue
        initial_key = key.removeprefix("model.")
        if initial_key not in initial or not _equal(value, initial[initial_key]):
            raise RuntimeError(f"Non-prompt model state changed: {key}")
        immutable_count += 1
    if set(initial) != {key.removeprefix("model.") for key in current}:
        raise RuntimeError("Current and initial model state keys differ")
    meta.update({
        "checkpoint_sha256": checkpoint_sha256,
        "initial_state_sha256": initial_state_sha256,
        "legacy_boundary_sha256": legacy_sha256,
    })
    return {
        "schema": "doco-table1-boundary-v2",
        "protocol_version": legacy["protocol_version"],
        "completed_domain_index": int(legacy["completed_domain_index"]),
        "meta": meta,
        "mutable_model": {prompt_key: current[prompt_key].detach().cpu().clone()},
        "optimizer": legacy["optimizer"],
        "adapted_prompt_stats": legacy["adapted_prompt_stats"],
        "ood_scores_pool": legacy["ood_scores_pool"],
        "ood_scores_pool_maxlen": legacy["ood_scores_pool_maxlen"],
        "train_info": legacy["train_info"],
        "rng": legacy["rng"],
        "mutable_state_audit": {
            "mutable_model_keys": [prompt_key],
            "immutable_model_tensors_verified_equal": immutable_count,
            "frozen_backbone_reference_sha256": checkpoint_sha256,
        },
    }


def verify_compact_equivalence(legacy, compact):
    checks = {
        "index": int(legacy["completed_domain_index"]) == int(compact["completed_domain_index"]),
        "prompt": _equal(legacy["model"]["model.prompts"], compact["mutable_model"]["model.prompts"]),
        "optimizer": _equal(legacy["optimizer"], compact["optimizer"]),
        "adapted_prompt_stats": _equal(legacy["adapted_prompt_stats"], compact["adapted_prompt_stats"]),
        "fifo": _equal(legacy["ood_scores_pool"], compact["ood_scores_pool"]),
        "fifo_maxlen": legacy["ood_scores_pool_maxlen"] == compact["ood_scores_pool_maxlen"],
        "train_info": _equal(legacy["train_info"], compact["train_info"]),
        "rng": _equal(legacy["rng"], compact["rng"]),
    }
    checks["pass"] = all(checks.values())
    return checks


def convert_legacy_checkpoint(source, destination, checkpoint_sha256, initial_state_sha256,
                              expected_legacy_sha256=None):
    source, destination = Path(source), Path(destination)
    legacy_sha = sha256_file(source)
    if expected_legacy_sha256 and legacy_sha != expected_legacy_sha256:
        raise RuntimeError(f"Legacy checkpoint SHA256 mismatch: {source}")
    legacy = torch.load(str(source), map_location="cpu")
    compact = compact_legacy_payload(legacy, checkpoint_sha256, initial_state_sha256, legacy_sha)
    checks = verify_compact_equivalence(legacy, compact)
    if not checks["pass"]:
        raise RuntimeError(f"Compact payload mismatch: {checks}")
    atomic_torch_save(destination, compact)
    persisted = torch.load(str(destination), map_location="cpu")
    persisted_checks = verify_compact_equivalence(legacy, persisted)
    if not persisted_checks["pass"]:
        raise RuntimeError(f"Persisted compact payload mismatch: {persisted_checks}")
    return {
        "legacy_sha256": legacy_sha,
        "compact_sha256": sha256_file(destination),
        "legacy_bytes": source.stat().st_size,
        "compact_bytes": destination.stat().st_size,
        "equivalence": persisted_checks,
    }
