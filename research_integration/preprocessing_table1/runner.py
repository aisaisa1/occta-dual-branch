"""Command-line entry point for one arm's FULL DOCO Table 1 execution."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

PACKAGE_ROOT = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_ROOT.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from research_integration.preprocessing_table1.protocol import (  # noqa: E402
    STREAMS, canonical_stream,
)
from research_integration.preprocessing_table1.preflight import run_static_preflight  # noqa: E402


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Native DOCO CVPR 2026 Table 1 A0/P1 continual runner",
    )
    parser.add_argument("--arm", choices=("A0", "P1"), required=True)
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--ood-datasets", nargs="+",
        default=[public for public, _, _ in STREAMS],
        help="Public or native aliases; output always follows frozen Table 1 order",
    )
    parser.add_argument("--output-root", default=r"D:\DOCO_PREPROCESSING\FULL_TABLE1")
    parser.add_argument("--data-root", default=r"D:\datasets\DOCO")
    parser.add_argument("--repo-root", default=str(REPO_ROOT))
    parser.add_argument(
        "--existing-a0",
        default=r"D:\DOCO_HCP\intervention_full_A0\A0_native",
        help="Strictly gated candidate for A0 Places365 reuse; rerun if any check fails",
    )
    parser.add_argument(
        "--reuse-existing-a0",
        action="store_true",
        help="Attempt reuse only when the strict static/runtime compatibility gate passes",
    )
    return parser.parse_args(argv)


def ordered_streams(values):
    requested = [canonical_stream(value) for value in values]
    if len(set(requested)) != len(requested):
        raise ValueError(f"Duplicate OOD datasets requested: {requested}")
    canonical_order = [public for public, _, _ in STREAMS]
    selected = set(requested)
    ordered = [name for name in canonical_order if name in selected]
    if set(ordered) != selected:
        raise ValueError(f"Cannot order requested streams: {requested}")
    return ordered


def _print_report(report):
    print(json.dumps({
        "status": report["status"],
        "mode": report["mode"],
        "arm": report["arm"],
        "streams": report["streams"],
        "blockers": report["blockers"],
        "a0_reuse": report.get("a0_reuse"),
    }, indent=2), flush=True)


def main(argv=None):
    args = parse_args(argv)
    started = time.perf_counter()
    try:
        streams = ordered_streams(args.ood_datasets)
    except ValueError as error:
        print(f"BLOCKED: {error}", file=sys.stderr, flush=True)
        return 2

    report = run_static_preflight(
        repo_root=args.repo_root,
        data_root=args.data_root,
        output_root=args.output_root,
        streams=streams,
        arm=args.arm,
        existing_a0_root=args.existing_a0,
        write=True,
    )
    _print_report(report)
    if report["status"] != "PASS":
        summary = {"status": "BLOCKED", "phase": "preflight", "blockers": report["blockers"]}
        print(json.dumps(summary, indent=2), flush=True)
        return 2
    if args.preflight_only:
        # No model, CUDA context, benchmark image decode, or inference.
        return 0

    from research_integration.preprocessing_table1.runtime import run_stream

    results = []
    for stream in streams:
        result = run_stream(
            output_root=args.output_root,
            data_root=args.data_root,
            arm=args.arm,
            stream_public=stream,
            resume=args.resume,
            preflight_report=report,
            reuse_existing=args.reuse_existing_a0,
        )
        results.append(result)
        print(json.dumps(result, indent=2), flush=True)

    summary = {
        "status": "COMPLETE",
        "arm": args.arm,
        "streams": results,
        "preflight": report["status"],
        "a0_reuse": report.get("a0_reuse"),
        "runtime_s": time.perf_counter() - started,
    }
    from research_integration.preprocessing_table1.artifacts import atomic_json
    atomic_json(Path(args.output_root) / args.arm / "RUNNER_SUMMARY.json", summary)
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
