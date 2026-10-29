"""Read-only audit of source_candidates.local.json.

This script does not load a model, extract features, or modify the source manifest.
It verifies path existence, label/head mapping, per-class counts, and class coverage,
then writes new JSON evidence to an explicitly requested output directory.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DEFAULT_CANDIDATES = REPO / "research_integration" / "dino_pr" / "source_candidates.local.json"
DEFAULT_HEAD_ORDER = REPO / "research_integration" / "dino_pr" / "head_class_order.local.json"
DEFAULT_INDEPENDENT_INDEX = (
    REPO / "research_integration" / "dino_pr" / "artifacts" / "imagenet_class_index.tensorflow.json"
)
DEFAULT_MAPPING_EVIDENCE = REPO / "research_integration" / "dino_pr" / "mapping_evidence.json"
DEFAULT_WEIGHTS_MANIFEST = REPO / "research_integration" / "dino_pr" / "weights_manifest.local.json"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_json(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def independent_wnids(index) -> list[str]:
    rows = []
    for key in sorted(index, key=int):
        value = index[key]
        if not isinstance(value, list) or len(value) != 2:
            raise ValueError("independent index rows must be [wnid, class_name]")
        rows.append(value[0])
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidates", type=Path, default=DEFAULT_CANDIDATES)
    parser.add_argument("--head-order", type=Path, default=DEFAULT_HEAD_ORDER)
    parser.add_argument("--independent-index", type=Path, default=DEFAULT_INDEPENDENT_INDEX)
    parser.add_argument("--mapping-evidence", type=Path, default=DEFAULT_MAPPING_EVIDENCE)
    parser.add_argument("--weights-manifest", type=Path, default=DEFAULT_WEIGHTS_MANIFEST)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output = args.output.resolve()
    if args.output.exists():
        raise SystemExit("refusing to overwrite existing audit output; choose a new path")

    candidates = load_json(args.candidates)
    head_order = load_json(args.head_order)
    independent_index = load_json(args.independent_index)
    mapping_evidence = load_json(args.mapping_evidence)
    weights_manifest = load_json(args.weights_manifest)
    samples = candidates.get("samples", [])

    labels = [row.get("label") for row in samples]
    label_counts = Counter(labels)
    class_counts = {str(label): int(label_counts.get(label, 0)) for label in range(1000)}
    missing_labels = [label for label in range(1000) if label_counts.get(label, 0) == 0]
    path_counts = Counter(row.get("path") for row in samples)
    sample_id_counts = Counter(row.get("sample_id") for row in samples)

    path_results = []
    parent_wnids_by_label = defaultdict(set)
    invalid_rows = []
    for position, row in enumerate(samples):
        path = Path(row.get("path", ""))
        label = row.get("label")
        exists = path.exists()
        is_file = path.is_file() if exists else False
        parent = path.parent.name if path.parent.name else ""
        expected_wnid = head_order[label] if isinstance(label, int) and 0 <= label < len(head_order) else None
        label_parent_ok = expected_wnid == parent
        if isinstance(label, int):
            parent_wnids_by_label[label].add(parent)
        if not (exists and is_file and label_parent_ok):
            invalid_rows.append({
                "position": position,
                "sample_id": row.get("sample_id"),
                "path": row.get("path"),
                "label": label,
                "exists": exists,
                "is_file": is_file,
                "parent": parent,
                "expected_wnid": expected_wnid,
            })
        path_results.append({
            "position": position,
            "exists": exists,
            "is_file": is_file,
            "label_parent_matches_head_order": label_parent_ok,
        })

    independent = independent_wnids(independent_index)
    head_order_mismatches = [
        {"label": i, "head_order": head_order[i], "independent_index": independent[i]}
        for i in range(min(len(head_order), len(independent)))
        if head_order[i] != independent[i]
    ]
    label_mapping_mismatches = [
        {
            "label": label,
            "expected_wnid": head_order[label],
            "observed_parent_wnids": sorted(parent_wnids_by_label[label]),
        }
        for label in range(1000)
        if sorted(parent_wnids_by_label[label]) != [head_order[label]]
    ]

    weights_head_sha256 = weights_manifest.get("head", {}).get("sha256")
    evidence_head_sha256 = mapping_evidence.get("head_sha256")
    expected_tf_sha256 = mapping_evidence.get("independent_index", {}).get("sha256")
    actual_tf_sha256 = sha256_file(args.independent_index)

    checks = {
        "schema_version": candidates.get("schema_version"),
        "candidate_count": len(samples),
        "unique_path_count": len(path_counts),
        "unique_sample_id_count": len(sample_id_counts),
        "duplicate_paths": sorted(path for path, count in path_counts.items() if count > 1),
        "duplicate_sample_ids": sorted(sample_id for sample_id, count in sample_id_counts.items() if count > 1),
        "paths_exist": sum(row["exists"] for row in path_results),
        "paths_are_files": sum(row["is_file"] for row in path_results),
        "label_parent_matches_head_order": sum(
            row["label_parent_matches_head_order"] for row in path_results
        ),
        "invalid_rows": invalid_rows,
        "labels_covered": len(label_counts),
        "missing_labels": missing_labels,
        "min_class_count": min(class_counts.values()),
        "max_class_count": max(class_counts.values()),
        "class_counts": class_counts,
        "head_order_length": len(head_order),
        "head_order_unique": len(set(head_order)),
        "independent_index_length": len(independent),
        "independent_index_unique": len(set(independent)),
        "head_order_vs_independent_mismatches": head_order_mismatches,
        "label_mapping_mismatches": label_mapping_mismatches,
        "weights_manifest_head_sha256": weights_head_sha256,
        "mapping_evidence_head_sha256": evidence_head_sha256,
        "head_sha256_matches": weights_head_sha256 == evidence_head_sha256,
        "independent_index_expected_sha256": expected_tf_sha256,
        "independent_index_actual_sha256": actual_tf_sha256,
        "independent_index_sha256_matches": expected_tf_sha256 == actual_tf_sha256,
        "mapping_evidence_status": mapping_evidence.get("status"),
        "mapping_evidence_classes": mapping_evidence.get("classes"),
        "automatic_remapping": mapping_evidence.get("automatic_remapping"),
        "purpose": candidates.get("purpose"),
        "selection_uses_model_scores": candidates.get("selection_uses_model_scores"),
        "selection_uses_target_labels": candidates.get("selection_uses_target_labels"),
        "labels_role": candidates.get("labels_role"),
        "total_train_images": candidates.get("total_train_images"),
        "features_extracted": False,
        "model_loaded": False,
        "candidate_manifest_modified": False,
    }

    feasibility = (
        "FEASIBLE_FOR_READ_ONLY_METADATA_AUDIT"
        if (
            len(samples) == 20000
            and len(path_counts) == 20000
            and len(sample_id_counts) == 20000
            and len(label_counts) == 1000
            and not missing_labels
            and not invalid_rows
            and not head_order_mismatches
            and not label_mapping_mismatches
            and len(head_order) == 1000
            and len(set(head_order)) == 1000
            and len(independent) == 1000
            and len(set(independent)) == 1000
            and head_order == independent
            and weights_head_sha256 == evidence_head_sha256
            and expected_tf_sha256 == actual_tf_sha256
            and mapping_evidence.get("automatic_remapping") is False
        )
        else "BLOCKED_OR_INCONSISTENT"
    )

    report = {
        "status": feasibility,
        "source_paths": str(args.candidates),
        "head_order_paths": str(args.head_order),
        "independent_index_paths": str(args.independent_index),
        "mapping_evidence_paths": str(args.mapping_evidence),
        "weights_manifest_paths": str(args.weights_manifest),
        "checks": checks,
        "interpretation": (
            "Metadata/path and class-coverage audit only; no feature extraction, "
            "model inference, or source-manifest modification."
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, sort_keys=True)
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
