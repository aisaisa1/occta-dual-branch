"""Offline paired analysis for completed B1 and immutable prior U1 results."""
import argparse
import csv
import hashlib
import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np

from .run_b1 import (
    ARMS,
    B1_ROOT,
    EXPECTED_NATIVE_HASHES,
    ROOT,
    STREAMS,
    U1_RESULTS,
    prompt_geometry,
    sha256_file,
    tree_fingerprint,
    write_csv,
)


METRICS = ("known_acc", "energy_auroc", "H_E")
BOOTSTRAP_SEED = 20261028
BOOTSTRAP_REPLICATES = 20000


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def index_b1(rows):
    indexed = {}
    for row in rows:
        key = (row["stream"], row["domain"], row["arm"])
        if key in indexed:
            raise RuntimeError(f"duplicate B1 metric: {key}")
        indexed[key] = row
    expected = sum(len(info["types"]) for info in STREAMS.values()) * len(ARMS)
    if len(indexed) != expected:
        raise RuntimeError(f"expected {expected} B1 domain metrics, found {len(indexed)}")
    return indexed


def index_u1(rows):
    domain_stream = {domain: stream for stream, info in STREAMS.items() for domain in info["types"]}
    indexed = {}
    for row in rows:
        key = (domain_stream[row["domain"]], row["domain"], row["arm"])
        if key in indexed:
            raise RuntimeError(f"duplicate U1 metric: {key}")
        indexed[key] = row
    if len(indexed) != 84:
        raise RuntimeError(f"expected 84 U1 domain metrics, found {len(indexed)}")
    return indexed


def paired_metric_rows(b1, u1):
    rows = []
    prior_arm = {"B2": "U2", "B3": "U3"}
    for stream, info in STREAMS.items():
        for position, domain in enumerate(info["types"]):
            baseline = b1[(stream, domain, "B0")]
            prior_baseline = u1[(stream, domain, "U0")]
            for arm in ("B2", "B3"):
                treatment = b1[(stream, domain, arm)]
                old = u1[(stream, domain, prior_arm[arm])]
                row = {
                    "stream": stream, "domain_index": position, "domain": domain,
                    "arm": arm, "baseline": "B0", "prior_arm": prior_arm[arm],
                }
                for metric in METRICS:
                    b0 = float(baseline[metric])
                    value = float(treatment[metric])
                    u0 = float(prior_baseline[metric])
                    prior = float(old[metric])
                    row[f"b0_{metric}"] = b0
                    row[f"arm_{metric}"] = value
                    row[f"delta_vs_b0_{metric}"] = value - b0
                    row[f"prior_delta_vs_u0_{metric}"] = prior - u0
                    row[f"change_from_prior_deficit_{metric}"] = (value - b0) - (prior - u0)
                rows.append(row)
    return rows


def bootstrap_mean_ci(values, seed=BOOTSTRAP_SEED, replicates=BOOTSTRAP_REPLICATES):
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("bootstrap values must be a nonempty vector")
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, values.size, size=(replicates, values.size))].mean(axis=1)
    low, high = np.quantile(means, [0.025, 0.975])
    return float(low), float(high)


def metric_summaries(metric_rows):
    grouped = defaultdict(list)
    for row in metric_rows:
        grouped[(row["stream"], row["arm"])].append(row)
    output = []
    for group_index, ((stream, arm), rows) in enumerate(grouped.items()):
        item = {"stream": stream, "arm": arm, "domains": len(rows)}
        for metric_index, metric in enumerate(METRICS):
            delta = np.asarray([row[f"delta_vs_b0_{metric}"] for row in rows])
            prior = np.asarray([row[f"prior_delta_vs_u0_{metric}"] for row in rows])
            did = delta - prior
            delta_ci = bootstrap_mean_ci(delta, BOOTSTRAP_SEED + group_index * 20 + metric_index)
            did_ci = bootstrap_mean_ci(did, BOOTSTRAP_SEED + group_index * 20 + 10 + metric_index)
            item.update({
                f"b0_mean_{metric}": float(np.mean([row[f"b0_{metric}"] for row in rows])),
                f"arm_mean_{metric}": float(np.mean([row[f"arm_{metric}"] for row in rows])),
                f"mean_delta_vs_b0_{metric}": float(delta.mean()),
                f"delta_ci95_low_{metric}": delta_ci[0],
                f"delta_ci95_high_{metric}": delta_ci[1],
                f"wins_{metric}": int((delta > 0).sum()),
                f"ties_{metric}": int((delta == 0).sum()),
                f"losses_{metric}": int((delta < 0).sum()),
                f"mean_prior_delta_vs_u0_{metric}": float(prior.mean()),
                f"mean_difference_in_differences_{metric}": float(did.mean()),
                f"did_ci95_low_{metric}": did_ci[0],
                f"did_ci95_high_{metric}": did_ci[1],
                f"did_improved_domains_{metric}": int((did > 0).sum()),
                f"did_tied_domains_{metric}": int((did == 0).sum()),
                f"did_worsened_domains_{metric}": int((did < 0).sum()),
            })
        output.append(item)
    return output


def locate_attempt(results, stream, arm):
    marker = json.loads((results / "pilot" / stream / arm / "complete.json").read_text(encoding="utf-8"))
    if marker.get("status") != "complete":
        raise RuntimeError(f"incomplete B1 arm: {stream}/{arm}")
    return Path(marker["attempt"])


def validate_integrity(results):
    gate_paths = {name: results / name for name in ("preflight.json", "smoke.json")}
    if not all(path.is_file() and json.loads(path.read_text(encoding="utf-8")).get("passed")
               for path in gate_paths.values()):
        raise RuntimeError("preflight or smoke gate is missing/failed")
    native_hashes = {name: sha256_file(ROOT / name) for name in EXPECTED_NATIVE_HASHES}
    if native_hashes != EXPECTED_NATIVE_HASHES:
        raise RuntimeError("frozen native hash mismatch")
    completion_count = domain_count = artifact_count = 0
    checkpoints = {}
    for stream, info in STREAMS.items():
        checkpoint = results / "checkpoints" / f"{stream}_post_batch0.pt"
        manifest_path = checkpoint.with_suffix(".json")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        checkpoint_hash = sha256_file(checkpoint)
        expected_manifest = {
            "stream": stream,
            "sha256": checkpoint_hash,
            "runner_sha256": sha256_file(B1_ROOT / "run_b1.py"),
            "cfg_sha256": EXPECTED_NATIVE_HASHES["imagenet/cfgs/ood_doco.yaml"],
            "preflight_sha256": sha256_file(gate_paths["preflight.json"]),
            "smoke_sha256": sha256_file(gate_paths["smoke.json"]),
        }
        if not all(manifest.get(key) == value for key, value in expected_manifest.items()):
            raise RuntimeError(f"checkpoint manifest mismatch: {stream}")
        signature_inputs = {
            "runner": expected_manifest["runner_sha256"],
            "cfg": expected_manifest["cfg_sha256"],
            "preflight": expected_manifest["preflight_sha256"],
            "smoke": expected_manifest["smoke_sha256"],
            "checkpoint": checkpoint_hash,
            "native": EXPECTED_NATIVE_HASHES,
        }
        signature = hashlib.sha256(json.dumps(signature_inputs, sort_keys=True).encode("utf-8")).hexdigest()
        checkpoints[stream] = {"path": str(checkpoint), "sha256": checkpoint_hash,
                               "bytes": checkpoint.stat().st_size, "run_signature": signature}
        for arm in ARMS:
            marker_path = results / "pilot" / stream / arm / "complete.json"
            marker = json.loads(marker_path.read_text(encoding="utf-8"))
            attempt = Path(marker["attempt"])
            status = json.loads((attempt / "status.json").read_text(encoding="utf-8"))
            expected_domains = list(info["types"])
            if (marker.get("status") != "complete" or marker.get("run_signature") != signature
                    or marker.get("attempt") != str((results / "pilot" / stream / arm / "attempts" / "a1").resolve())
                    or [row["domain"] for row in marker.get("domains", [])] != expected_domains
                    or status != marker):
                raise RuntimeError(f"completion marker mismatch: {stream}/{arm}")
            completion_count += 1
            domain_count += len(expected_domains)
            for domain in expected_domains:
                for filename in ("metrics.json", "batch_trace.csv", "samples.npz", "prompt_vectors.npz"):
                    if not (attempt / domain / filename).is_file():
                        raise RuntimeError(f"missing artifact: {stream}/{arm}/{domain}/{filename}")
                    artifact_count += 1
    return {
        "passed": True,
        "completion_markers": completion_count,
        "domain_arm_units": domain_count,
        "required_domain_artifacts": artifact_count,
        "checkpoints": checkpoints,
        "native_hashes": native_hashes,
        "pilot_fingerprint": tree_fingerprint(results / "pilot"),
        "checkpoint_fingerprint": tree_fingerprint(results / "checkpoints"),
    }


def audit_samples(results):
    audits = []
    for stream, info in STREAMS.items():
        attempts = {arm: locate_attempt(results, stream, arm) for arm in ARMS}
        for domain_index, domain in enumerate(info["types"]):
            samples = {}
            traces = {}
            for arm in ARMS:
                with np.load(attempts[arm] / domain / "samples.npz", allow_pickle=False) as archive:
                    required = ("paths", "indices", "labels", "native_mask", "effective_mask",
                                "predictions", "routing_predictions")
                    samples[arm] = {name: archive[name] for name in required}
                traces[arm] = read_csv(attempts[arm] / domain / "batch_trace.csv")
                if len(traces[arm]) != 156 or any(len(value) != 9984 for value in samples[arm].values()):
                    raise RuntimeError(f"sample/trace cardinality mismatch: {stream}/{domain}/{arm}")
                for batch, row in enumerate(traces[arm]):
                    start, stop = batch * 64, (batch + 1) * 64
                    labels = samples[arm]["labels"][start:stop]
                    native = samples[arm]["native_mask"][start:stop].astype(bool)
                    effective = samples[arm]["effective_mask"][start:stop].astype(bool)
                    routing = samples[arm]["routing_predictions"][start:stop]
                    known = (labels >= 0) & (labels < 1000)
                    expected = native if domain_index == 0 and batch == 0 else (
                        native if arm == "B0" else native | known if arm == "B2" else known)
                    accepted, recovered = known & native, known & ~native
                    checks = {
                        "effective_mask": np.array_equal(effective, expected),
                        "native_count": int(row["native_count"]) == int(native.sum()),
                        "effective_count": int(row["effective_count"]) == int(effective.sum()),
                        "accepted_known_n": int(row["accepted_known_n"]) == int(accepted.sum()),
                        "accepted_known_correct": int(row["accepted_known_correct"])
                        == int(((routing == labels) & accepted).sum()),
                        "recovered_known_n": int(row["recovered_known_n"]) == int(recovered.sum()),
                        "recovered_known_correct": int(row["recovered_known_correct"])
                        == int(((routing == labels) & recovered).sum()),
                    }
                    if not all(checks.values()):
                        failed = [name for name, passed in checks.items() if not passed]
                        raise RuntimeError(f"telemetry mismatch: {stream}/{domain}/{arm}/batch{batch}: {failed}")
            for name in ("paths", "indices", "labels"):
                if not all(np.array_equal(samples["B0"][name], samples[arm][name]) for arm in ("B2", "B3")):
                    raise RuntimeError(f"arm sample-order mismatch: {stream}/{domain}/{name}")
            if domain_index == 0:
                for name in samples["B0"]:
                    if not all(np.array_equal(samples["B0"][name][:64], samples[arm][name][:64])
                               for arm in ("B2", "B3")):
                        raise RuntimeError(f"shared batch-0 mismatch: {stream}/{domain}/{name}")
            audits.append({"stream": stream, "domain": domain, "samples": 9984,
                           "batches": 156, "passed": True})
    return audits


def prompt_rows(results):
    rows = []
    for stream, info in STREAMS.items():
        attempts = {arm: locate_attempt(results, stream, arm) for arm in ARMS}
        for domain_index, domain in enumerate(info["types"]):
            vectors = {}
            for arm in ARMS:
                path = attempts[arm] / domain / "prompt_vectors.npz"
                with np.load(path, allow_pickle=False) as archive:
                    vectors[arm] = {name: archive[name] for name in ("before", "after", "live_delta")}
            shape = vectors["B0"]["after"].shape
            if any(value[name].shape != shape for value in vectors.values()
                   for name in ("before", "after", "live_delta")):
                raise RuntimeError(f"prompt shape mismatch: {stream}/{domain}")
            for arm in ("B2", "B3"):
                for batch in range(shape[0]):
                    state = prompt_geometry(vectors[arm]["after"][batch], vectors["B0"]["after"][batch])
                    direction = prompt_geometry(
                        vectors[arm]["live_delta"][batch], vectors["B0"]["live_delta"][batch])
                    rows.append({
                        "stream": stream, "domain_index": domain_index, "domain": domain,
                        "batch": batch, "stream_batch": domain_index * 156 + batch, "arm": arm,
                        "state_distance_vs_b0": state["distance"], "state_cosine_vs_b0": state["cosine"],
                        "update_distance_vs_b0": direction["distance"],
                        "update_cosine_vs_b0": direction["cosine"],
                    })
    return rows


def arm_metric_rows(b1):
    rows = []
    for stream, info in STREAMS.items():
        for arm in ARMS:
            domains = [b1[(stream, domain, arm)] for domain in info["types"]]
            item = {"stream": stream, "arm": arm, "domains": len(domains)}
            for metric in METRICS:
                item[f"mean_{metric}"] = float(np.mean([float(row[metric]) for row in domains]))
            rows.append(item)
    return rows


def telemetry_rows(results):
    rows = []
    int_fields = ("native_count", "effective_count", "known_count", "unknown_count",
                  "selected_known", "selected_unknown", "accepted_known_n",
                  "accepted_known_correct", "recovered_known_n", "recovered_known_correct",
                  "optimizer_steps", "skipped_update")
    float_fields = ("loss_raw", "loss_adapt", "gradient_norm_mean", "prompt_delta_norm")
    for stream, info in STREAMS.items():
        for arm in ARMS:
            attempt = locate_attempt(results, stream, arm)
            traces = [row for domain in info["types"]
                      for row in read_csv(attempt / domain / "batch_trace.csv")]
            totals = {name: sum(int(row[name]) for row in traces) for name in int_fields}
            item = {"stream": stream, "arm": arm, "batches": len(traces),
                    "samples": totals["known_count"] + totals["unknown_count"]}
            item.update({f"total_{name}": value for name, value in totals.items()})
            item["mean_native_count"] = totals["native_count"] / len(traces)
            item["mean_effective_count"] = totals["effective_count"] / len(traces)
            item["effective_over_native"] = totals["effective_count"] / totals["native_count"]
            item["selected_known_fraction"] = totals["selected_known"] / totals["effective_count"]
            item["accepted_known_accuracy"] = (
                totals["accepted_known_correct"] / totals["accepted_known_n"])
            item["recovered_known_accuracy"] = (
                totals["recovered_known_correct"] / totals["recovered_known_n"])
            for name in float_fields:
                item[f"mean_{name}"] = float(np.mean([float(row[name]) for row in traces]))
            item["final_prompt_distance_checkpoint"] = float(traces[-1]["prompt_distance_checkpoint"])
            rows.append(item)
    return rows


def prompt_trajectory_summaries(geometry_rows):
    grouped = defaultdict(list)
    for row in geometry_rows:
        grouped[(row["stream"], row["arm"])].append(row)
    output = []
    for (stream, arm), rows in grouped.items():
        rows = sorted(rows, key=lambda row: row["stream_batch"])
        distance = np.asarray([row["state_distance_vs_b0"] for row in rows])
        cosine = np.asarray([np.nan if row["update_cosine_vs_b0"] is None
                             else row["update_cosine_vs_b0"] for row in rows])
        quarter = max(1, len(rows) // 4)
        output.append({
            "stream": stream, "arm": arm, "batches": len(rows),
            "mean_state_distance_vs_b0": float(distance.mean()),
            "median_state_distance_vs_b0": float(np.median(distance)),
            "max_state_distance_vs_b0": float(distance.max()),
            "final_state_distance_vs_b0": float(distance[-1]),
            "early_quarter_mean_state_distance": float(distance[:quarter].mean()),
            "late_quarter_mean_state_distance": float(distance[-quarter:].mean()),
            "mean_update_cosine_vs_b0": float(np.nanmean(cosine)),
            "early_quarter_mean_update_cosine": float(np.nanmean(cosine[:quarter])),
            "late_quarter_mean_update_cosine": float(np.nanmean(cosine[-quarter:])),
        })
    return output


def b0_u0_parity(b1, u1):
    output = []
    for stream, info in STREAMS.items():
        item = {"stream": stream, "domains": len(info["types"])}
        for metric in METRICS:
            differences = [abs(float(b1[(stream, domain, "B0")][metric])
                               - float(u1[(stream, domain, "U0")][metric]))
                           for domain in info["types"]]
            item[f"max_abs_difference_{metric}"] = max(differences)
        output.append(item)
    return output


def summaries(metric_rows, geometry_rows):
    geometry = defaultdict(list)
    for row in geometry_rows:
        geometry[(row["stream"], row["arm"])].append(row)
    output = metric_summaries(metric_rows)
    for item in output:
        key = (item["stream"], item["arm"])
        geo = geometry[key]
        item["mean_prompt_state_distance_vs_b0"] = float(np.mean([row["state_distance_vs_b0"] for row in geo]))
        cosines = [row["update_cosine_vs_b0"] for row in geo if row["update_cosine_vs_b0"] is not None]
        item["mean_update_cosine_vs_b0"] = float(np.mean(cosines)) if cosines else None
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=B1_ROOT / "results" / "b1_001")
    parser.add_argument("--u1-results", type=Path, default=U1_RESULTS)
    parser.add_argument("--out-dir", type=Path)
    args = parser.parse_args()
    args.results = args.results.resolve()
    args.u1_results = args.u1_results.resolve()
    args.out_dir = (args.out_dir or args.results / "analysis").resolve()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    integrity = validate_integrity(args.results)
    pilot_before = integrity["pilot_fingerprint"]
    checkpoint_before = integrity["checkpoint_fingerprint"]
    u1_before = tree_fingerprint(args.u1_results)
    b1 = index_b1(read_csv(args.results / "domain_metrics.csv"))
    u1 = index_u1(read_csv(args.u1_results / "domain_metrics.csv"))
    metrics = paired_metric_rows(b1, u1)
    sample_audits = audit_samples(args.results)
    geometry = prompt_rows(args.results)
    summary = summaries(metrics, geometry)
    arm_metrics = arm_metric_rows(b1)
    telemetry = telemetry_rows(args.results)
    trajectories = prompt_trajectory_summaries(geometry)
    baseline_parity = b0_u0_parity(b1, u1)
    write_csv(args.out_dir / "paired_metrics.csv", metrics)
    write_csv(args.out_dir / "prompt_geometry.csv", geometry)
    write_csv(args.out_dir / "summary.csv", summary)
    write_csv(args.out_dir / "arm_metrics.csv", arm_metrics)
    write_csv(args.out_dir / "telemetry_summary.csv", telemetry)
    write_csv(args.out_dir / "prompt_trajectory_summary.csv", trajectories)
    write_csv(args.out_dir / "b0_u0_parity.csv", baseline_parity)
    (args.out_dir / "integrity.json").write_text(json.dumps(integrity, indent=2), encoding="utf-8")
    report = {
        "interpretation": "descriptive paired diagnostic; no causal claim",
        "execution_environment": {"CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES")},
        "bootstrap": {"unit": "paired domain", "replicates": BOOTSTRAP_REPLICATES,
                      "base_seed": BOOTSTRAP_SEED, "seed_schedule": "deterministic metric offsets",
                      "interval": "percentile 95%"},
        "paired_domain_rows": len(metrics), "prompt_geometry_rows": len(geometry),
        "sample_audits": sample_audits,
        "summaries": summary, "arm_metrics": arm_metrics, "telemetry": telemetry,
        "prompt_trajectories": trajectories, "b0_u0_parity": baseline_parity,
        "integrity": integrity, "prior_u1": str(args.u1_results),
        "u1_input_fingerprint_before_analysis": u1_before,
    }
    (args.out_dir / "report_inputs.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    if tree_fingerprint(args.u1_results) != u1_before:
        raise RuntimeError("immutable U1 input changed during analysis")
    if tree_fingerprint(args.results / "pilot") != pilot_before:
        raise RuntimeError("immutable B1 pilot input changed during analysis")
    if tree_fingerprint(args.results / "checkpoints") != checkpoint_before:
        raise RuntimeError("immutable B1 checkpoint input changed during analysis")
    if {name: sha256_file(ROOT / name) for name in EXPECTED_NATIVE_HASHES} != EXPECTED_NATIVE_HASHES:
        raise RuntimeError("native source changed during analysis")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
