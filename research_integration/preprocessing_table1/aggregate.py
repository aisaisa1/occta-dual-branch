"""Aggregate validated Table 1 artifacts into paper-format exports."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from research_integration.preprocessing_table1.artifacts import atomic_bytes, atomic_json, read_json, sha256_file  # noqa: E402
from research_integration.preprocessing_table1.protocol import (  # noqa: E402
    A0_METHOD, CORRUPTIONS, DELTA_METHOD, INCOMPLETE, P1_METHOD, PAPER_METHOD,
    PUBLISHED, STREAMS, TABLE_COLUMNS, aggregate_domains, canonical_json_hash,
    code_hashes, h_score, protocol_identity,
)
from research_integration.preprocessing_table1.runtime import (  # noqa: E402
    validate_domain_complete, validate_stream_complete,
)

PER_CORRUPTION_COLUMNS = (
    "Arm", "Stream", "DomainIndex", "Corruption", "Status",
    "ACC", "AUC", "H", "ACC_pct", "AUC_pct", "H_pct",
    "AUC_MLS", "AUC_Energy", "AUC_MSP",
    "KnownTotal", "UnknownTotal", "Samples", "Batches",
    "NativeRouteCount", "RuntimeS", "PeakVRAMMiB", "SampleIDSHA256",
)
DELTA_COLUMNS = (
    "Scope", "Stream", "DomainIndex", "Corruption",
    "Delta_ACC_pct", "Delta_AUC_pct", "Delta_H_pct",
    "A0_SampleIDSHA256", "P1_SampleIDSHA256", "Comparable", "Reason",
)


def _protocol_hash():
    return canonical_json_hash(protocol_identity(code_hashes(REPO_ROOT)))


def _read_domain(output_root: Path, arm: str, stream: str, index: int, corruption: str, protocol_hash):
    directory = output_root / arm / stream / "domains" / f"{index:02d}_{corruption}"
    if not directory.is_dir():
        return {"status": "INCOMPLETE", "directory": str(directory), "reason": "missing directory"}
    if not (directory / "COMPLETE.json").is_file():
        return {"status": "INCOMPLETE", "directory": str(directory), "reason": "partial domain without marker"}
    ok, detail = validate_domain_complete(directory, index, corruption, protocol_hash)
    if not ok:
        return {"status": "INVALID", "directory": str(directory), "reason": detail}
    metrics = read_json(directory / "metrics.json")
    marker = read_json(directory / "COMPLETE.json")
    return {"status": "COMPLETE", "metrics": metrics, "marker": marker, "directory": str(directory)}


def collect_arm(output_root: Path, arm: str, protocol_hash):
    result = {}
    for public, _, _ in STREAMS:
        stream_root = output_root / arm / public
        stream_ok, stream_detail = validate_stream_complete(stream_root, arm, public, protocol_hash)
        domains = [
            _read_domain(output_root, arm, public, index, corruption, protocol_hash)
            for index, corruption in enumerate(CORRUPTIONS)
        ]
        complete = all(record["status"] == "COMPLETE" for record in domains)
        if complete and not stream_ok:
            result[public] = {
                "status": "INVALID", "reason": stream_detail, "domains": domains,
                "stream_marker": str(stream_root / "STREAM_COMPLETE.json"),
            }
            continue
        record = {
            "status": "COMPLETE" if complete else "INCOMPLETE",
            "reason": None if complete else stream_detail,
            "domains": domains,
            "stream_marker": str(stream_root / "STREAM_COMPLETE.json"),
        }
        if complete:
            metrics = [domain["metrics"] for domain in domains]
            record["aggregate"] = aggregate_domains(metrics)
            record["initial_state_sha256"] = (
                read_json(stream_root / "INITIAL_STATE.json").get("initial_state_sha256")
                if (stream_root / "INITIAL_STATE.json").is_file() else None
            )
        result[public] = record
    complete_streams = [record for record in result.values() if record["status"] == "COMPLETE"]
    if len(complete_streams) == len(STREAMS):
        from research_integration.preprocessing_table1.protocol import aggregate_streams
        result["_overall"] = {"status": "COMPLETE", "aggregate": aggregate_streams({
            name: result[name]["aggregate"] for name, _, _ in STREAMS
        })}
    else:
        result["_overall"] = {
            "status": "INCOMPLETE",
            "reason": f"{len(complete_streams)}/6 streams complete",
        }
    return result


def _percent(value):
    return None if value is None else float(value) * 100.0


def _cell_percent(value):
    return INCOMPLETE if value is None else _percent(value)


def _stream_cells(collection, stream):
    record = collection[stream]
    if record["status"] != "COMPLETE":
        return None, None, None
    aggregate = record["aggregate"]
    return aggregate["acc"], aggregate["auc"], aggregate["h"]


def build_table_rows(collections):
    paper = []
    for public, _, label in STREAMS:
        paper.extend([PUBLISHED[public]["acc"], PUBLISHED[public]["auc"]])
    paper.extend([PUBLISHED["avg_acc"], PUBLISHED["avg_auc"], PUBLISHED["h_score"]])

    measured = {}
    for arm, method in (("A0", A0_METHOD), ("P1", P1_METHOD)):
        collection = collections.get(arm, {})
        row = [method]
        for public, _, _ in STREAMS:
            acc, auc, _ = _stream_cells(collection, public)
            row.extend([_cell_percent(acc), _cell_percent(auc)])
        overall = collection.get("_overall", {"status": "INCOMPLETE"})
        if overall["status"] == "COMPLETE":
            row.extend([
                _percent(overall["aggregate"]["avg_acc"]),
                _percent(overall["aggregate"]["avg_auc"]),
                _percent(overall["aggregate"]["overall_h"]),
            ])
        else:
            row.extend([INCOMPLETE, INCOMPLETE, INCOMPLETE])
        measured[arm] = row

    delta = [DELTA_METHOD]
    a0, p1 = collections.get("A0", {}), collections.get("P1", {})
    for public, _, _ in STREAMS:
        a0_acc, a0_auc, _ = _stream_cells(a0, public)
        p1_acc, p1_auc, _ = _stream_cells(p1, public)
        delta.extend([
            INCOMPLETE if None in (a0_acc, p1_acc) else (p1_acc - a0_acc) * 100.0,
            INCOMPLETE if None in (a0_auc, p1_auc) else (p1_auc - a0_auc) * 100.0,
        ])
    if (
        a0.get("_overall", {}).get("status") == "COMPLETE"
        and p1.get("_overall", {}).get("status") == "COMPLETE"
    ):
        delta.extend([
            p1["_overall"]["aggregate"]["avg_acc"] * 100.0 - a0["_overall"]["aggregate"]["avg_acc"] * 100.0,
            p1["_overall"]["aggregate"]["avg_auc"] * 100.0 - a0["_overall"]["aggregate"]["avg_auc"] * 100.0,
            p1["_overall"]["aggregate"]["overall_h"] * 100.0 - a0["_overall"]["aggregate"]["overall_h"] * 100.0,
        ])
    else:
        delta.extend([INCOMPLETE, INCOMPLETE, INCOMPLETE])

    return [
        dict(zip(TABLE_COLUMNS, [PAPER_METHOD] + paper)),
        dict(zip(TABLE_COLUMNS, measured["A0"])),
        dict(zip(TABLE_COLUMNS, measured["P1"])),
        dict(zip(TABLE_COLUMNS, delta)),
    ]


def build_per_corruption_rows(collections):
    rows = []
    for arm in ("A0", "P1"):
        for public, _, _ in STREAMS:
            collection = collections.get(arm, {})
            record = collection.get(public, {"status": "INCOMPLETE", "domains": []})
            for index, corruption in enumerate(CORRUPTIONS):
                domain = record["domains"][index] if index < len(record["domains"]) else {
                    "status": "INCOMPLETE", "reason": "missing domain record",
                }
                base = {"Arm": arm, "Stream": public, "DomainIndex": index, "Corruption": corruption}
                if domain["status"] != "COMPLETE":
                    rows.append({**base, "Status": "INCOMPLETE", **{
                        key: INCOMPLETE for key in PER_CORRUPTION_COLUMNS if key not in base and key != "Status"
                    }})
                    continue
                metrics = domain["metrics"]
                rows.append({
                    **base,
                    "Status": "COMPLETE",
                    "ACC": metrics["acc"], "AUC": metrics["auc"], "H": metrics["h"],
                    "ACC_pct": metrics["acc"] * 100.0, "AUC_pct": metrics["auc"] * 100.0,
                    "H_pct": metrics["h"] * 100.0,
                    "AUC_MLS": metrics["auc_mls"], "AUC_Energy": metrics["auc_energy"],
                    "AUC_MSP": metrics["auc_msp"],
                    "KnownTotal": metrics["known_total"], "UnknownTotal": metrics["unknown_total"],
                    "Samples": metrics["n_samples"], "Batches": metrics["batches"],
                    "NativeRouteCount": metrics["native_route_count"],
                    "RuntimeS": metrics["runtime_s"], "PeakVRAMMiB": metrics["peak_vram_mib"],
                    "SampleIDSHA256": metrics["sample_id_sha256"],
                })
    return rows


def build_paired_delta_rows(collections):
    rows = []
    a0, p1 = collections.get("A0", {}), collections.get("P1", {})
    for public, _, _ in STREAMS:
        a0_stream, p1_stream = a0.get(public, {}), p1.get(public, {})
        for index, corruption in enumerate(CORRUPTIONS):
            a0_domain = a0_stream.get("domains", [])[index] if index < len(a0_stream.get("domains", [])) else {}
            p1_domain = p1_stream.get("domains", [])[index] if index < len(p1_stream.get("domains", [])) else {}
            comparable = (
                a0_domain.get("status") == "COMPLETE"
                and p1_domain.get("status") == "COMPLETE"
                and a0_domain["metrics"]["sample_id_sha256"] == p1_domain["metrics"]["sample_id_sha256"]
            )
            reason = "paired canonical IDs/order and both complete" if comparable else (
                a0_domain.get("reason") or p1_domain.get("reason")
                or ("sample ID/order mismatch" if a0_domain.get("status") == p1_domain.get("status") == "COMPLETE"
                    else "incomplete domain")
            )
            base = {
                "Scope": "domain", "Stream": public, "DomainIndex": index, "Corruption": corruption,
                "A0_SampleIDSHA256": a0_domain.get("metrics", {}).get("sample_id_sha256", ""),
                "P1_SampleIDSHA256": p1_domain.get("metrics", {}).get("sample_id_sha256", ""),
                "Comparable": "YES" if comparable else "NO", "Reason": reason,
            }
            if comparable:
                rows.append({
                    **base,
                    "Delta_ACC_pct": (p1_domain["metrics"]["acc"] - a0_domain["metrics"]["acc"]) * 100.0,
                    "Delta_AUC_pct": (p1_domain["metrics"]["auc"] - a0_domain["metrics"]["auc"]) * 100.0,
                    "Delta_H_pct": (p1_domain["metrics"]["h"] - a0_domain["metrics"]["h"]) * 100.0,
                })
            else:
                rows.append({**base, "Delta_ACC_pct": INCOMPLETE, "Delta_AUC_pct": INCOMPLETE,
                             "Delta_H_pct": INCOMPLETE})
        a0_cells = _stream_cells(a0, public)
        p1_cells = _stream_cells(p1, public)
        comparable = all(value is not None for value in a0_cells + p1_cells)
        rows.append({
            "Scope": "stream_mean", "Stream": public, "DomainIndex": "", "Corruption": "",
            "Delta_ACC_pct": INCOMPLETE if not comparable else (p1_cells[0] - a0_cells[0]) * 100.0,
            "Delta_AUC_pct": INCOMPLETE if not comparable else (p1_cells[1] - a0_cells[1]) * 100.0,
            "Delta_H_pct": INCOMPLETE if not comparable else (p1_cells[2] - a0_cells[2]) * 100.0,
            "A0_SampleIDSHA256": "", "P1_SampleIDSHA256": "",
            "Comparable": "YES" if comparable else "NO",
            "Reason": "all 15 paired domains" if comparable else "one or more paired domains incomplete",
        })
    if (
        a0.get("_overall", {}).get("status") == "COMPLETE"
        and p1.get("_overall", {}).get("status") == "COMPLETE"
    ):
        rows.append({
            "Scope": "overall", "Stream": "ALL", "DomainIndex": "", "Corruption": "",
            "Delta_ACC_pct": (p1["_overall"]["aggregate"]["avg_acc"] - a0["_overall"]["aggregate"]["avg_acc"]) * 100.0,
            "Delta_AUC_pct": (p1["_overall"]["aggregate"]["avg_auc"] - a0["_overall"]["aggregate"]["avg_auc"]) * 100.0,
            "Delta_H_pct": (p1["_overall"]["aggregate"]["overall_h"] - a0["_overall"]["aggregate"]["overall_h"]) * 100.0,
            "A0_SampleIDSHA256": "", "P1_SampleIDSHA256": "",
            "Comparable": "YES", "Reason": "all 90 paired domains",
        })
    else:
        rows.append({
            "Scope": "overall", "Stream": "ALL", "DomainIndex": "", "Corruption": "",
            "Delta_ACC_pct": INCOMPLETE, "Delta_AUC_pct": INCOMPLETE, "Delta_H_pct": INCOMPLETE,
            "A0_SampleIDSHA256": "", "P1_SampleIDSHA256": "",
            "Comparable": "NO", "Reason": "requires all six streams complete in both arms",
        })
    return rows


def _format_csv(value):
    return INCOMPLETE if value is None or value == INCOMPLETE else repr(value) if isinstance(value, float) else value


def _write_csv(path: Path, columns, rows):
    lines = []
    from io import StringIO
    buffer = StringIO()
    writer = csv.DictWriter(buffer, fieldnames=columns, extrasaction="ignore")
    writer.writeheader()
    for row in rows:
        writer.writerow({column: _format_csv(row.get(column, "")) for column in columns})
    atomic_bytes(path, buffer.getvalue().encode("utf-8"))


def _display(value):
    if value is None or value == INCOMPLETE:
        return INCOMPLETE
    return f"{float(value):.1f}"


def build_markdown(table_rows, collections):
    lines = ["# FULL DOCO Table 1", "", "| " + " | ".join(TABLE_COLUMNS) + " |",
             "|" + "|".join(["---"] * len(TABLE_COLUMNS)) + "|"]
    for row in table_rows:
        values = []
        for column in TABLE_COLUMNS:
            value = row[column]
            if column == "Method":
                values.append(str(value))
            else:
                values.append(str(value) if isinstance(value, str) else _display(value))
        lines.append("| " + " | ".join(values) + " |")
    lines.extend([
        "",
        "Values are percentages. Measured CSV cells retain full precision; this table is rounded to one decimal.",
        "The published H-score is a reference constant, not recomputed.",
        "",
        "## Completeness",
    ])
    for arm in ("A0", "P1"):
        complete = [name for name, _, _ in STREAMS if collections.get(arm, {}).get(name, {}).get("status") == "COMPLETE"]
        lines.append(f"- {arm}: {len(complete)}/6 complete streams" + ("" if len(complete) == 6 else " (`NA/INCOMPLETE`)"))
    return "\n".join(lines) + "\n"


def build_protocol_audit(collections, protocol_hash, preflight_reports):
    rounded_stream_h = [
        2.0 * PUBLISHED[name]["acc"] * PUBLISHED[name]["auc"]
        / (PUBLISHED[name]["acc"] + PUBLISHED[name]["auc"])
        for name, _, _ in STREAMS
    ]
    mean_rounded_stream_h = sum(rounded_stream_h) / len(rounded_stream_h)
    harmonic_of_rounded_averages = (
        2.0 * PUBLISHED["avg_acc"] * PUBLISHED["avg_auc"]
        / (PUBLISHED["avg_acc"] + PUBLISHED["avg_auc"])
    )
    identity = protocol_identity(code_hashes(REPO_ROOT))
    lines = [
        "# PROTOCOL AUDIT - FULL DOCO Table 1 A0/P1",
        "",
        f"- Protocol hash: `{protocol_hash}`",
        f"- Protocol version: `{identity['protocol_version']}`",
        "- Main AUC: native evaluator entropy score, `roc_auc_score(ID=1, OOD=0)`.",
        "- Auxiliary AUCs: MLS, Energy, MSP are retained but are not Table 1 columns.",
        "- Domain H: `2*ACC*AUC/(ACC+AUC)`, or zero only for a zero denominator.",
        "- Stream H: arithmetic mean of 15 domain H values.",
        "- Overall H: arithmetic mean of all 90 domain H values (equivalently six stream means).",
        "- Avg ACC/AUC: arithmetic means of six stream means. No harmonic-of-averages substitution is used.",
        "- Target labels are recorded only by the evaluator; adaptation receives images only.",
        "- No CP, WordNet, admission filter, extra loss, routing change, or optimizer change is present.",
        "",
        "## Preflight",
    ]
    for arm in ("A0", "P1"):
        report = preflight_reports.get(arm)
        if not report:
            lines.append(f"- {arm}: report missing")
            continue
        lines.append(f"- {arm}: `{report.get('status')}`; mode `{report.get('mode')}`; blockers={len(report.get('blockers', []))}")
        for blocker in report.get("blockers", []):
            lines.append(f"  - BLOCKER: {blocker}")
        reuse = report.get("a0_reuse", {})
        lines.append(
            f"- {arm} existing A0 reuse: eligible={reuse.get('eligible')}; "
            f"decision={reuse.get('comparability')}; "
            f"paper-canonical claim={reuse.get('local_manifest_is_paper_canonical', False)}"
        )
        for blocker in reuse.get("blockers", []):
            lines.append(f"  - Reuse blocker: {blocker}")
    lines.extend([
        "",
        "## Canonical Sample IDs and Order",
        "- The official manifest used by `CustomImageFolder` exists under `imagenet/robustbench/data/` when its SHA and 50,000-entry count pass preflight.",
        "- Each domain stores the exact evaluated path-order SHA256; A0/P1 deltas are emitted only when both hashes match.",
        "- Missing manifest entries or missing selected files block the run; samples are never replaced or reselected.",
        "",
        "## Published H Diagnostic (Not a Recomputation)",
        f"- Published constants: Avg ACC={PUBLISHED['avg_acc']}, Avg AUC={PUBLISHED['avg_auc']}, H={PUBLISHED['h_score']}.",
        f"- Diagnostic mean of per-stream harmonics computed from rounded published stream cells: {mean_rounded_stream_h:.6f} "
        f"({mean_rounded_stream_h - PUBLISHED['h_score']:+.6f} percentage points versus published H).",
        f"- Diagnostic harmonic mean of rounded published Avg ACC/AUC: {harmonic_of_rounded_averages:.6f} "
        f"({harmonic_of_rounded_averages - PUBLISHED['h_score']:+.6f} percentage points versus published H).",
        "- Both diagnostics use rounded published values and cannot recover the true mean of 90 unrounded domain H values; neither replaces the published H constant.",
        "",
        "## Completeness and Parity",
    ])
    for arm in ("A0", "P1"):
        record = collections.get(arm, {})
        complete = [name for name, _, _ in STREAMS if record.get(name, {}).get("status") == "COMPLETE"]
        lines.append(f"- {arm}: {len(complete)}/6 complete; incomplete cells are `NA/INCOMPLETE`.")
    if all(
        collections.get(arm, {}).get("_overall", {}).get("status") == "COMPLETE"
        for arm in ("A0", "P1")
    ):
        lines.append("- A0/P1 parity: all 90 paired domain IDs/orders are available; deltas are measured.")
    else:
        lines.append("- Paper parity: NOT CLAIMED because one or more measured streams are incomplete.")
    lines.extend(["", "## Frozen Code Identity"])
    for name, digest in sorted(identity["code_sha256"].items()):
        lines.append(f"- `{name}`: `{digest}`")
    return "\n".join(lines) + "\n"


def _load_preflight(output_root: Path):
    reports = {}
    for arm in ("A0", "P1"):
        path = output_root / "preflight" / f"{arm}_preflight.json"
        if path.is_file():
            reports[arm] = read_json(path)
    return reports


def _write_xlsx(path: Path, table_rows, per_rows, delta_rows, audit_text):
    from openpyxl import Workbook
    from openpyxl.styles import Font
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "TABLE1"
    sheet.append(list(TABLE_COLUMNS))
    for cell in sheet[1]:
        cell.font = Font(bold=True)
    for row in table_rows:
        sheet.append([row[column] for column in TABLE_COLUMNS])

    for title, columns, rows in (
        ("PER_CORRUPTION", PER_CORRUPTION_COLUMNS, per_rows),
        ("PAIRED_DELTAS", DELTA_COLUMNS, delta_rows),
    ):
        worksheet = workbook.create_sheet(title)
        worksheet.append(list(columns))
        for cell in worksheet[1]:
            cell.font = Font(bold=True)
        for row in rows:
            worksheet.append([row.get(column, "") for column in columns])

    audit = workbook.create_sheet("PROTOCOL_AUDIT")
    for line in audit_text.splitlines():
        audit.append([line])
    from io import BytesIO
    buffer = BytesIO()
    workbook.save(buffer)
    atomic_bytes(path, buffer.getvalue())


def _write_figure(path: Path, collections):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figure, axes = plt.subplots(3, 2, figsize=(12, 12), sharex=True)
    for axis, (public, _, label) in zip(axes.flat, STREAMS):
        x = list(range(len(CORRUPTIONS)))
        for arm, color in (("A0", "#1f77b4"), ("P1", "#d62728")):
            acc_values, auc_values = [], []
            record = collections.get(arm, {}).get(public, {"domains": []})
            for index in range(len(CORRUPTIONS)):
                domain = record.get("domains", [])[index] if index < len(record.get("domains", [])) else {}
                if domain.get("status") == "COMPLETE":
                    acc_values.append(domain["metrics"]["acc"] * 100.0)
                    auc_values.append(domain["metrics"]["auc"] * 100.0)
                else:
                    acc_values.append(float("nan"))
                    auc_values.append(float("nan"))
            axis.plot(x, acc_values, marker="o", color=color, label=f"{arm} ACC")
            axis.plot(x, auc_values, marker="s", linestyle="--", color=color, alpha=0.7, label=f"{arm} AUC")
        axis.set_title(label)
        axis.set_ylim(0, 100)
        axis.grid(alpha=0.25)
        axis.set_xticks(x)
        axis.set_xticklabels(CORRUPTIONS, rotation=90, fontsize=7)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    if handles:
        figure.legend(handles, labels, loc="upper center", ncol=4)
    else:
        figure.text(0.5, 0.96, "No completed measured domains yet (NA/INCOMPLETE)", ha="center")
    figure.suptitle("FULL DOCO Table 1 per-corruption curves (published stream constants are not curves)")
    figure.tight_layout(rect=(0, 0, 1, 0.96))
    from io import BytesIO
    buffer = BytesIO()
    figure.savefig(buffer, format="png", dpi=160)
    plt.close(figure)
    atomic_bytes(path, buffer.getvalue())


def aggregate(output_root):
    output_root = Path(output_root)
    protocol_hash = _protocol_hash()
    preflight_reports = _load_preflight(output_root)
    collections = {arm: collect_arm(output_root, arm, protocol_hash) for arm in ("A0", "P1")}
    table_rows = build_table_rows(collections)
    per_rows = build_per_corruption_rows(collections)
    delta_rows = build_paired_delta_rows(collections)
    audit_text = build_protocol_audit(collections, protocol_hash, preflight_reports)
    markdown = build_markdown(table_rows, collections)

    output_root.mkdir(parents=True, exist_ok=True)

    def table_csv_bytes():
        from io import StringIO
        buffer = StringIO()
        writer = csv.DictWriter(buffer, fieldnames=TABLE_COLUMNS)
        writer.writeheader()
        for row in table_rows:
            writer.writerow({column: _format_csv(row[column]) for column in TABLE_COLUMNS})
        return buffer.getvalue().encode("utf-8")

    atomic_bytes(output_root / "TABLE1_RESULTS.csv", table_csv_bytes())
    atomic_bytes(output_root / "TABLE1_RESULTS.md", markdown.encode("utf-8"))
    atomic_bytes(output_root / "PROTOCOL_AUDIT.md", audit_text.encode("utf-8"))
    _write_csv(output_root / "PER_CORRUPTION.csv", PER_CORRUPTION_COLUMNS, per_rows)
    _write_csv(output_root / "PAIRED_DELTAS.csv", DELTA_COLUMNS, delta_rows)
    _write_xlsx(output_root / "TABLE1_RESULTS.xlsx", table_rows, per_rows, delta_rows, audit_text)
    _write_figure(output_root / "DOMAIN_CURVES.png", collections)

    outputs = {}
    for name in (
        "TABLE1_RESULTS.csv", "TABLE1_RESULTS.md", "TABLE1_RESULTS.xlsx",
        "PER_CORRUPTION.csv", "PAIRED_DELTAS.csv", "DOMAIN_CURVES.png",
        "PROTOCOL_AUDIT.md",
    ):
        path = output_root / name
        outputs[name] = {"bytes": path.stat().st_size, "sha256": sha256_file(path)}
    summary = {
        "status": "COMPLETE_EXPORTS",
        "protocol_hash": protocol_hash,
        "outputs": outputs,
        "completeness": {
            arm: {
                "complete_streams": [
                    name for name, _, _ in STREAMS
                    if collections[arm].get(name, {}).get("status") == "COMPLETE"
                ],
                "overall": collections[arm]["_overall"]["status"],
            }
            for arm in ("A0", "P1")
        },
        "paper_parity_claimed": all(
            collections[arm]["_overall"]["status"] == "COMPLETE" for arm in ("A0", "P1")
        ),
    }
    atomic_json(output_root / "AGGREGATION_SUMMARY.json", summary)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description="Aggregate FULL DOCO Table 1 artifacts")
    parser.add_argument("--output-root", default=r"D:\DOCO_PREPROCESSING\FULL_TABLE1")
    args = parser.parse_args(argv)
    summary = aggregate(args.output_root)
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
