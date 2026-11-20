"""Frozen protocol and metric aggregation for the DOCO Table 1 A0/P1 runner.

This module deliberately has no torch, dataset, or model imports so protocol and
aggregation tests never initialize CUDA.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

PROTOCOL_VERSION = "doco-table1-a0-p1-v1"
CORRUPTIONS = (
    "gaussian_noise", "shot_noise", "impulse_noise", "defocus_blur", "glass_blur",
    "motion_blur", "zoom_blur", "snow", "frost", "fog", "brightness", "contrast",
    "elastic_transform", "pixelate", "jpeg_compression",
)
STREAMS = (
    ("places365", "places365", "Places"),
    ("textures", "textures", "Texture"),
    ("inaturalist", "inaturalist", "iNatur."),
    ("sun", "sun", "SUN"),
    ("ssb_hard", "ssb-hard", "SSB-H."),
    ("ninco", "ninco_ood_classes", "NINCO"),
)
STREAM_ALIASES = {}
for _public, _native, _label in STREAMS:
    for _alias in {_public, _native, _native.replace("-", "_")}:
        STREAM_ALIASES[_alias] = _public

EXPECTED_NOMINAL_ID = 5000
EXPECTED_NOMINAL_OOD = 5000
EXPECTED_EVALUATED_ID = 4992
EXPECTED_EVALUATED_OOD = 4992
EXPECTED_SAMPLES = 9984
EXPECTED_BATCHES = 156
SEVERITY = 5
KAPPA = 0.5
SEED = 1
BATCH_SIZE = 64
SOURCE_SAMPLES = 300
PROMPT_LENGTH = 8
PROMPT_VALUES = 6144
WARMUP_STEPS = 50
REFINE_STEPS = 1
STRUCTURAL_BETA = 0.5
EMA_ALPHA = 0.999
FIFO_SIZE = 512
KMEANS_K = 2
NUM_CLASSES = 1000

TABLE_COLUMNS = (
    "Method", "Places ACC", "Places AUC", "Texture ACC", "Texture AUC",
    "iNatur. ACC", "iNatur. AUC", "SUN ACC", "SUN AUC", "SSB-H. ACC",
    "SSB-H. AUC", "NINCO ACC", "NINCO AUC", "Avg ACC", "Avg AUC", "H-score",
)
PAPER_METHOD = "DOCO paper CVPR 2026"
A0_METHOD = "A0 Native reproduction"
P1_METHOD = "P1 Preprocessing corrected"
DELTA_METHOD = "P1 minus A0 paired deltas"
METHOD_ROWS = (PAPER_METHOD, A0_METHOD, P1_METHOD, DELTA_METHOD)
INCOMPLETE = "NA/INCOMPLETE"

# User-supplied published reference constants, in percent. These are never
# recomputed from reproduction measurements.
PUBLISHED = {
    "places365": {"acc": 61.8, "auc": 80.6},
    "textures": {"acc": 61.0, "auc": 84.6},
    "inaturalist": {"acc": 61.4, "auc": 95.7},
    "sun": {"acc": 61.5, "auc": 92.2},
    "ssb_hard": {"acc": 61.9, "auc": 65.9},
    "ninco": {"acc": 61.5, "auc": 77.4},
    "avg_acc": 61.5,
    "avg_auc": 82.7,
    "h_score": 70.1,
}

FROZEN_CONFIG = {
    "benchmark": "imagenet_c",
    "severity": SEVERITY,
    "kappa": KAPPA,
    "nominal_id": EXPECTED_NOMINAL_ID,
    "nominal_ood": EXPECTED_NOMINAL_OOD,
    "evaluated_id": EXPECTED_EVALUATED_ID,
    "evaluated_ood": EXPECTED_EVALUATED_OOD,
    "samples": EXPECTED_SAMPLES,
    "batches": EXPECTED_BATCHES,
    "architecture": "Standard_VITB",
    "timm_model": "vit_base_patch16_224",
    "num_classes": NUM_CLASSES,
    "batch_size": BATCH_SIZE,
    "seed": SEED,
    "drop_last": True,
    "source_samples": SOURCE_SAMPLES,
    "adaptation": "doco",
    "optimizer": "AdamW",
    "optimizer_lr": 0.1,
    "optimizer_betas": [0.9, 0.999],
    "optimizer_weight_decay": 0.01,
    "warmup_steps": WARMUP_STEPS,
    "refine_steps": REFINE_STEPS,
    "structural_beta": STRUCTURAL_BETA,
    "prompt_length": PROMPT_LENGTH,
    "prompt_values": PROMPT_VALUES,
    "ema_alpha": EMA_ALPHA,
    "fifo_size": FIFO_SIZE,
    "kmeans_k": KMEANS_K,
    "kmeans_random_state": 0,
    "kmeans_n_init": 10,
    "target_label_adaptation": False,
    "cp_wordnet_admission_filtering": False,
    "main_auc": "native evaluator entropy (ID=1, OOD=0)",
    "aggregation": "mean domain ACC/AUC/H; H is mean of domain harmonic means",
}
CODE_FILES = (
    "imagenet/octta_data.py",
    "imagenet/octta_metrics.py",
    "imagenet/octta_methods.py",
    "imagenet/octta_main.py",
    "imagenet/method/doco.py",
    "imagenet/method/vpt.py",
    "imagenet/robustbench/loaders.py",
    "imagenet/robustbench/model_zoo/imagenet.py",
    "imagenet/robustbench/utils.py",
)


def canonical_stream(value: str) -> str:
    key = str(value).strip().lower()
    if key not in STREAM_ALIASES:
        raise ValueError(f"Unknown OOD stream {value!r}; expected {[s[0] for s in STREAMS]}")
    return STREAM_ALIASES[key]


def stream_spec(public_name: str):
    public_name = canonical_stream(public_name)
    return next(spec for spec in STREAMS if spec[0] == public_name)


def h_score(acc: float, auc: float) -> float:
    acc, auc = float(acc), float(auc)
    denominator = acc + auc
    return 2.0 * acc * auc / denominator if denominator != 0.0 else 0.0


def arithmetic_mean(values) -> float:
    values = list(values)
    if not values:
        raise ValueError("Refusing to aggregate an empty metric sequence")
    return float(sum(float(value) for value in values) / len(values))


def aggregate_domains(domain_metrics) -> dict:
    """Aggregate exactly 15 corruption records in the frozen order."""
    rows = list(domain_metrics)
    if len(rows) != len(CORRUPTIONS):
        raise ValueError(f"Expected 15 domains, got {len(rows)}")
    actual = tuple(row["corruption"] for row in rows)
    if actual != CORRUPTIONS:
        raise ValueError(f"Corruption order mismatch: {actual}")
    for row in rows:
        for key in ("acc", "auc", "h"):
            value = float(row[key])
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"Metric {key} outside [0,1]: {value}")
        expected_h = h_score(row["acc"], row["auc"])
        if abs(float(row["h"]) - expected_h) > 1e-12:
            raise ValueError(f"Invalid H in {row['corruption']}: {row['h']} != {expected_h}")
    return {
        "acc": arithmetic_mean(row["acc"] for row in rows),
        "auc": arithmetic_mean(row["auc"] for row in rows),
        "h": arithmetic_mean(row["h"] for row in rows),
    }


def aggregate_streams(stream_metrics) -> dict:
    """Aggregate six streams; Overall_H is the mean of the 90 domain H values."""
    if tuple(stream_metrics) != tuple(spec[0] for spec in STREAMS):
        raise ValueError("Streams must be complete and in frozen Table 1 order")
    streams = [stream_metrics[name] for name, _, _ in STREAMS]
    return {
        "avg_acc": arithmetic_mean(stream["acc"] for stream in streams),
        "avg_auc": arithmetic_mean(stream["auc"] for stream in streams),
        "overall_h": arithmetic_mean(stream["h"] for stream in streams),
    }


def canonical_json_hash(value) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def paths_hash(paths) -> str:
    # Match the existing native audit convention exactly.
    return hashlib.sha256("\n".join(map(str, paths)).encode("utf-8")).hexdigest()


def protocol_identity(code_hashes: dict) -> dict:
    return {
        "protocol_version": PROTOCOL_VERSION,
        "config": FROZEN_CONFIG,
        "corruptions": list(CORRUPTIONS),
        "streams": [{"public": p, "native": n, "label": l} for p, n, l in STREAMS],
        "code_sha256": dict(sorted(code_hashes.items())),
    }


def code_hashes(repo_root: Path) -> dict:
    from .artifacts import sha256_file
    return {name: sha256_file(repo_root / name) for name in CODE_FILES}
