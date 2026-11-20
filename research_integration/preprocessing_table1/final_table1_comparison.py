"""Build a final Table 1 comparison from validated clean-run artifacts only."""
from __future__ import annotations

import argparse
import ast
import csv
from io import BytesIO, StringIO
from pathlib import Path

from .aggregate import (
    REPO_ROOT, _protocol_hash, aggregate, build_paired_delta_rows, build_table_rows,
    collect_arm,
)
from .artifacts import atomic_bytes
from .protocol import STREAMS, TABLE_COLUMNS


OUTPUT_COLUMNS = ("Result Type",) + TABLE_COLUMNS
REFERENCE_PATH = REPO_ROOT / "reproduction" / "phase2" / "plan.py"
REFERENCE_NAMES = ("PAPER_METHODS", "METHOD_PAPER_NAME", "_TABLE1")
REFERENCE_STREAMS = {
    "places365": "places365",
    "textures": "textures",
    "inaturalist": "inaturalist",
    "sun": "sun",
    "ssb_hard": "ssb-hard",
    "ninco": "ninco_ood_classes",
}


def _reference_values():
    tree = ast.parse(REFERENCE_PATH.read_text(encoding="utf-8-sig"), filename=str(REFERENCE_PATH))
    values = {}
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        for target in node.targets:
            if isinstance(target, ast.Name) and target.id in REFERENCE_NAMES:
                values[target.id] = ast.literal_eval(node.value)
    if set(values) != set(REFERENCE_NAMES):
        raise RuntimeError(f"Missing published Table 1 literals in {REFERENCE_PATH}")
    methods, names, table = (values[name] for name in REFERENCE_NAMES)
    if len(methods) != 13 or set(methods) != set(table) or set(methods) != set(names):
        raise RuntimeError("Published Table 1 reference must contain exactly 13 named methods")
    return methods, names, table


def _published_rows():
    methods, names, table = _reference_values()
    rows = []
    for method in methods:
        source = table[method]
        row = {"Result Type": "Paper published", "Method": names[method]}
        for public, _, label in STREAMS:
            acc, auc = source[REFERENCE_STREAMS[public]]
            row[f"{label} ACC"] = acc
            row[f"{label} AUC"] = auc
        row["Avg ACC"], row["Avg AUC"], row["H-score"] = source["_avg"]
        rows.append(row)
    return rows


def _validated_local_rows(output_root: Path):
    protocol_hash = _protocol_hash()
    collections = {arm: collect_arm(output_root, arm, protocol_hash) for arm in ("A0", "P1")}
    if any(collections[arm]["_overall"]["status"] != "COMPLETE" for arm in collections):
        raise RuntimeError("Clean Table 1 artifacts are incomplete or fail protocol validation")
    paired = build_paired_delta_rows(collections)
    domains = [row for row in paired if row["Scope"] == "domain"]
    if len(domains) != 90 or any(
        row["Comparable"] != "YES" or row["A0_SampleIDSHA256"] != row["P1_SampleIDSHA256"]
        for row in domains
    ):
        raise RuntimeError("Clean A0/P1 domain pairing is incomplete or has non-matching sample IDs")
    rows = {row["Method"]: row for row in build_table_rows(collections)}
    return [
        {"Result Type": "Local measured", **rows["A0 Native reproduction"]},
        {"Result Type": "Local measured", **rows["P1 Preprocessing corrected"]},
        {"Result Type": "Paired local delta (P1-A0)", **rows["P1 minus A0 paired deltas"]},
    ], len(domains), protocol_hash


def _write_csv(path: Path, rows):
    buffer = StringIO()
    writer = csv.DictWriter(buffer, fieldnames=OUTPUT_COLUMNS)
    writer.writeheader()
    writer.writerows(rows)
    atomic_bytes(path, buffer.getvalue().encode("utf-8"))


def _write_markdown(path: Path, rows, protocol_hash, paired_domains):
    lines = [
        "# Final DOCO Table 1 Comparison",
        "",
        f"- Local artifact protocol hash: `{protocol_hash}`",
        f"- Local validation: 180 complete domains; {paired_domains}/90 A0/P1 paired domains have matching sample IDs.",
        f"- Published rows: transcribed reference in `{REFERENCE_PATH.relative_to(REPO_ROOT)}` (arXiv:2604.21772v1).",
        "- A0, P1, and P1-A0 rows are local clean-run artifacts; published rows are not local reruns.",
        "",
        "| " + " | ".join(OUTPUT_COLUMNS) + " |",
        "|" + "|".join(["---"] * len(OUTPUT_COLUMNS)) + "|",
    ]
    for row in rows:
        values = []
        for column in OUTPUT_COLUMNS:
            value = row[column]
            values.append(f"{value:.5f}" if isinstance(value, float) else str(value))
        lines.append("| " + " | ".join(values) + " |")
    atomic_bytes(path, ("\n".join(lines) + "\n").encode("utf-8"))


def _write_xlsx(path: Path, rows, protocol_hash, paired_domains):
    from openpyxl import Workbook
    from openpyxl.styles import Font

    workbook = Workbook()
    table = workbook.active
    table.title = "FINAL_TABLE1"
    table.append(list(OUTPUT_COLUMNS))
    for cell in table[1]:
        cell.font = Font(bold=True)
    for row in rows:
        table.append([row[column] for column in OUTPUT_COLUMNS])
    table.freeze_panes = "C2"

    validation = workbook.create_sheet("VALIDATION")
    validation.append(["Check", "Value"])
    for cell in validation[1]:
        cell.font = Font(bold=True)
    validation.append(["Protocol hash", protocol_hash])
    validation.append(["Validated complete domains", 180])
    validation.append(["Validated paired domains", paired_domains])
    validation.append(["Matching paired sample IDs", "90/90"])
    validation.append(["Published reference", str(REFERENCE_PATH.relative_to(REPO_ROOT))])
    validation.append(["Published methods", 13])
    buffer = BytesIO()
    workbook.save(buffer)
    atomic_bytes(path, buffer.getvalue())


def export_final_comparison(output_root):
    output_root = Path(output_root)
    # Regenerate the ordinary exports first. aggregate() validates every domain
    # marker and its hashes before any final comparison row is constructed.
    summary = aggregate(output_root)
    rows = _published_rows()
    local_rows, paired_domains, protocol_hash = _validated_local_rows(output_root)
    if summary["protocol_hash"] != protocol_hash:
        raise RuntimeError("Aggregation and final-comparison protocol hashes differ")
    rows.extend(local_rows)
    if len(rows) != 16:
        raise RuntimeError(f"Expected 13 published + 3 local rows, got {len(rows)}")
    _write_csv(output_root / "FINAL_TABLE1_COMPARISON.csv", rows)
    _write_markdown(output_root / "FINAL_TABLE1_COMPARISON.md", rows, protocol_hash, paired_domains)
    _write_xlsx(output_root / "FINAL_TABLE1_COMPARISON.xlsx", rows, protocol_hash, paired_domains)
    return {
        "protocol_hash": protocol_hash,
        "published_rows": 13,
        "local_rows": 3,
        "paired_domains": paired_domains,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description="Export validated final DOCO Table 1 comparison")
    parser.add_argument("--output-root", required=True)
    args = parser.parse_args(argv)
    print(export_final_comparison(args.output_root))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
