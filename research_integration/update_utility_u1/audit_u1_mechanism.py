"""Offline, read-only mechanism audit for completed U1 results."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


ARMS = ("U0", "U1", "U2", "U3")
STREAMS = {
    "imagenet_c": (
        "gaussian_noise", "shot_noise", "impulse_noise", "defocus_blur",
        "glass_blur", "motion_blur", "zoom_blur", "snow", "frost", "fog",
        "brightness", "contrast", "elastic_transform", "pixelate",
        "jpeg_compression",
    ),
    "laion_c": (
        "mosaic", "vertical_lines", "glitched", "luminance",
        "geometric_shapes", "sticker",
    ),
}
DOMAIN_METRICS = ("H_E", "known_acc", "energy_auroc")
TRACE_FIELDS = (
    "batch", "domain", "arm", "native_update_count", "native_count",
    "known_count", "unknown_count", "selected_count",
    "native_false_rejected_known", "native_false_admitted_unknown",
    "skipped_update", "prompt_change_norm", "gradient_norm",
    "gradient_norm_mean", "gradient_steps", "loss_raw", "loss_new",
    "loss_adapt", "loss_scale_selected_over_native", "n_samples",
)
PAIR_SIGNALS = (
    "selected_count", "native_count", "loss_scale_selected_over_native",
    "loss_raw", "loss_adapt", "gradient_norm", "prompt_change_norm",
)


def tree_fingerprint(root):
    files = sorted(path for path in root.rglob("*") if path.is_file())
    digest = hashlib.sha256()
    for path in files:
        digest.update(path.relative_to(root).as_posix().encode("utf-8"))
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return {
        "file_count": len(files),
        "byte_count": sum(path.stat().st_size for path in files),
        "sha256": digest.hexdigest(),
    }


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows):
    if not rows:
        raise RuntimeError(f"refusing empty output: {path}")
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def selected_composition(arm, row):
    selected = int(row["selected_count"])
    false_unknown = int(row["native_false_admitted_unknown"])
    selected_unknown = false_unknown if arm in ("U0", "U2") else 0
    return selected - selected_unknown, selected_unknown


def numeric_trace(row):
    out = dict(row)
    for key in (
        "batch", "native_update_count", "native_count", "known_count",
        "unknown_count", "selected_count", "native_false_rejected_known",
        "native_false_admitted_unknown", "skipped_update", "gradient_steps",
        "n_samples",
    ):
        out[key] = int(row[key])
    for key in (
        "prompt_change_norm", "gradient_norm", "gradient_norm_mean",
        "loss_raw", "loss_new", "loss_adapt",
        "loss_scale_selected_over_native",
    ):
        out[key] = float(row[key])
    return out


def quantile(values, q):
    return float(np.quantile(np.asarray(values, dtype=np.float64), q))


def pearson(x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.size < 3 or np.std(x) == 0 or np.std(y) == 0:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def rankdata(values):
    values = np.asarray(values, dtype=np.float64)
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(values.size, dtype=np.float64)
    start = 0
    while start < values.size:
        end = start + 1
        while end < values.size and values[order[end]] == values[order[start]]:
            end += 1
        ranks[order[start:end]] = (start + end - 1) / 2 + 1
        start = end
    return ranks


def spearman(x, y):
    return pearson(rankdata(x), rankdata(y))


def load_inputs(root):
    metrics = {}
    traces = {}
    for stream, domains in STREAMS.items():
        for arm in ARMS:
            complete = root / "pilot" / stream / arm / "complete.json"
            marker = json.loads(complete.read_text(encoding="utf-8"))
            if marker.get("status") != "complete":
                raise RuntimeError(f"incomplete arm: {stream}/{arm}")
            attempt = Path(marker["attempt"])
            for domain_index, domain in enumerate(domains):
                metric_path = attempt / domain / "metrics.json"
                metric = json.loads(metric_path.read_text(encoding="utf-8"))
                if metric["domain"] != domain or metric["arm"] != arm:
                    raise RuntimeError(f"metric identity mismatch: {metric_path}")
                metrics[(stream, domain, arm)] = metric
                trace_path = attempt / domain / "batch_trace.csv"
                with open(trace_path, newline="", encoding="utf-8") as handle:
                    reader = csv.DictReader(handle)
                    if tuple(reader.fieldnames) != TRACE_FIELDS:
                        raise RuntimeError(f"trace schema mismatch: {trace_path}")
                    rows = [numeric_trace(row) for row in reader]
                if len(rows) != 156 or [row["batch"] for row in rows] != list(range(156)):
                    raise RuntimeError(f"trace chronology mismatch: {trace_path}")
                traces[(stream, domain, arm)] = rows
            if [item["domain"] for item in marker["domains"]] != list(domains):
                raise RuntimeError(f"domain order mismatch: {stream}/{arm}")
    if len(metrics) != 84 or len(traces) != 84:
        raise RuntimeError("expected 84 metric and trace inputs")
    return metrics, traces


def paired_domains(metrics):
    rows = []
    for stream, domains in STREAMS.items():
        for domain_index, domain in enumerate(domains):
            baseline = metrics[(stream, domain, "U0")]
            for arm in ARMS[1:]:
                treatment = metrics[(stream, domain, arm)]
                row = {
                    "stream": stream, "domain_index": domain_index,
                    "domain": domain, "arm": arm, "baseline": "U0",
                }
                for metric in DOMAIN_METRICS:
                    row[f"u0_{metric}"] = baseline[metric]
                    row[f"arm_{metric}"] = treatment[metric]
                    row[f"delta_{metric}"] = treatment[metric] - baseline[metric]
                rows.append(row)
    return rows


def all_arm_domain_contrasts(metrics):
    rows = []
    pairs = (("U1", "U0"), ("U2", "U0"), ("U3", "U0"),
             ("U2", "U3"), ("U1", "U3"), ("U1", "U2"))
    for stream, domains in STREAMS.items():
        for domain_index, domain in enumerate(domains):
            for arm, reference in pairs:
                left = metrics[(stream, domain, arm)]
                right = metrics[(stream, domain, reference)]
                row = {
                    "stream": stream, "domain_index": domain_index, "domain": domain,
                    "arm": arm, "reference": reference,
                }
                for metric in DOMAIN_METRICS:
                    row[f"arm_{metric}"] = left[metric]
                    row[f"reference_{metric}"] = right[metric]
                    row[f"delta_{metric}"] = left[metric] - right[metric]
                rows.append(row)
    return rows


def paired_batches(traces):
    rows = []
    for stream, domains in STREAMS.items():
        for domain_index, domain in enumerate(domains):
            baseline = traces[(stream, domain, "U0")]
            for arm in ARMS[1:]:
                treatment = traces[(stream, domain, arm)]
                for batch, (u0, other) in enumerate(zip(baseline, treatment)):
                    if u0["known_count"] != other["known_count"] or u0["unknown_count"] != other["unknown_count"]:
                        raise RuntimeError(f"sample composition mismatch: {stream}/{domain}/{arm}/{batch}")
                    u0_known, u0_unknown = selected_composition("U0", u0)
                    arm_known, arm_unknown = selected_composition(arm, other)
                    row = {
                        "stream": stream, "stream_batch": domain_index * 156 + batch,
                        "domain_index": domain_index, "domain": domain,
                        "batch": batch, "phase": "bootstrap" if domain_index == 0 and batch == 0 else "refine",
                        "arm": arm, "known_count": u0["known_count"],
                        "unknown_count": u0["unknown_count"],
                        "u0_selected_known": u0_known, "u0_selected_unknown": u0_unknown,
                        "arm_selected_known": arm_known, "arm_selected_unknown": arm_unknown,
                        "u0_skipped": u0["skipped_update"], "arm_skipped": other["skipped_update"],
                    }
                    for signal in PAIR_SIGNALS:
                        row[f"u0_{signal}"] = u0[signal]
                        row[f"arm_{signal}"] = other[signal]
                        row[f"delta_{signal}"] = other[signal] - u0[signal]
                    row["gradient_ratio_arm_over_u0"] = (
                        other["gradient_norm"] / u0["gradient_norm"]
                        if u0["gradient_norm"] else None)
                    rows.append(row)
    return rows


def mechanism_summary(traces):
    rows = []
    for stream, domains in STREAMS.items():
        for arm in ARMS:
            all_rows = [row for domain in domains for row in traces[(stream, domain, arm)]]
            for phase, phase_rows in (
                ("all", all_rows),
                ("bootstrap", [all_rows[0]]),
                ("refine", all_rows[1:]),
            ):
                selected_known, selected_unknown = zip(
                    *(selected_composition(arm, row) for row in phase_rows))
                selected = [row["selected_count"] for row in phase_rows]
                scale = [row["loss_scale_selected_over_native"] for row in phase_rows]
                gradient = [row["gradient_norm"] for row in phase_rows]
                prompt = [row["prompt_change_norm"] for row in phase_rows]
                item = {
                    "stream": stream, "arm": arm, "phase": phase,
                    "batches": len(phase_rows), "skipped_batches": sum(row["skipped_update"] for row in phase_rows),
                    "mean_selected": float(np.mean(selected)),
                    "mean_selected_known": float(np.mean(selected_known)),
                    "mean_selected_unknown": float(np.mean(selected_unknown)),
                    "selected_unknown_fraction": sum(selected_unknown) / sum(selected) if sum(selected) else 0.0,
                    "mean_loss_scale": float(np.mean(scale)),
                    "p05_loss_scale": quantile(scale, 0.05), "p95_loss_scale": quantile(scale, 0.95),
                    "mean_loss_raw": float(np.mean([row["loss_raw"] for row in phase_rows])),
                    "mean_loss_adapt": float(np.mean([row["loss_adapt"] for row in phase_rows])),
                    "median_gradient_norm": float(np.median(gradient)),
                    "p95_gradient_norm": quantile(gradient, 0.95), "max_gradient_norm": max(gradient),
                    "median_prompt_change_norm": float(np.median(prompt)),
                    "p95_prompt_change_norm": quantile(prompt, 0.95), "max_prompt_change_norm": max(prompt),
                }
                rows.append(item)
    return rows


def first_divergences(pairs):
    rows = []
    for stream in STREAMS:
        for arm in ("U2", "U3"):
            subset = [row for row in pairs if row["stream"] == stream and row["arm"] == arm]
            subset.sort(key=lambda row: row["stream_batch"])
            for signal in PAIR_SIGNALS:
                first = next((row for row in subset if abs(row[f"delta_{signal}"]) > 1e-12), None)
                rows.append({
                    "stream": stream, "arm": arm, "signal": signal,
                    "first_stream_batch": first["stream_batch"] if first else None,
                    "domain": first["domain"] if first else None,
                    "batch": first["batch"] if first else None,
                    "u0_value": first[f"u0_{signal}"] if first else None,
                    "arm_value": first[f"arm_{signal}"] if first else None,
                    "delta": first[f"delta_{signal}"] if first else None,
                })
    return rows


def associations(batch_pairs, domain_pairs):
    rows = []
    for stream in STREAMS:
        for arm in ("U2", "U3"):
            batches = [row for row in batch_pairs if row["stream"] == stream and row["arm"] == arm and row["phase"] == "refine"]
            prompt_delta = [abs(row["delta_prompt_change_norm"]) for row in batches]
            for predictor in ("selected_count", "loss_scale_selected_over_native", "gradient_norm"):
                values = [abs(row[f"delta_{predictor}"]) for row in batches]
                rows.append({
                    "level": "batch_refine", "stream": stream, "arm": arm,
                    "outcome": "abs_delta_prompt_change_norm",
                    "predictor": f"abs_delta_{predictor}", "n": len(values),
                    "pearson_r": pearson(values, prompt_delta),
                    "spearman_rho": spearman(values, prompt_delta),
                })
            domains = [row for row in domain_pairs if row["stream"] == stream and row["arm"] == arm]
            for predictor in ("selected_count", "loss_scale_selected_over_native", "gradient_norm", "prompt_change_norm"):
                predictor_values = []
                for domain_row in domains:
                    matching = [row for row in batches if row["domain"] == domain_row["domain"]]
                    predictor_values.append(float(np.mean([row[f"delta_{predictor}"] for row in matching])))
                outcome = [row["delta_H_E"] for row in domains]
                rows.append({
                    "level": "domain", "stream": stream, "arm": arm,
                    "outcome": "delta_H_E", "predictor": f"mean_delta_{predictor}",
                    "n": len(domains), "pearson_r": pearson(predictor_values, outcome),
                    "spearman_rho": spearman(predictor_values, outcome),
                })
    return rows


def trajectory_windows(batch_pairs):
    rows = []
    for stream, domains in STREAMS.items():
        total_batches = len(domains) * 156
        for arm in ("U2", "U3"):
            arm_rows = [row for row in batch_pairs if row["stream"] == stream and row["arm"] == arm]
            for window in range(4):
                subset = [row for row in arm_rows
                          if min(3, 4 * row["stream_batch"] // total_batches) == window]
                item = {
                    "stream": stream, "arm": arm, "stream_quartile": window + 1,
                    "batches": len(subset),
                }
                for signal in ("selected_count", "loss_scale_selected_over_native",
                               "gradient_norm", "prompt_change_norm"):
                    values = [row[f"delta_{signal}"] for row in subset]
                    item[f"mean_delta_{signal}"] = float(np.mean(values))
                    item[f"mean_abs_delta_{signal}"] = float(np.mean(np.abs(values)))
                rows.append(item)
    return rows


def gradient_spikes(batch_pairs):
    rows = []
    for stream in STREAMS:
        for arm in ("U2", "U3"):
            subset = [row for row in batch_pairs
                      if row["stream"] == stream and row["arm"] == arm
                      and row["phase"] == "refine"]
            gradients = np.asarray([row["arm_gradient_norm"] for row in subset])
            prompt_deltas = np.asarray([abs(row["delta_prompt_change_norm"]) for row in subset])
            threshold = float(np.quantile(gradients, 0.95))
            spike = gradients >= threshold
            rows.append({
                "stream": stream, "arm": arm, "definition": "arm_gradient_norm>=arm_refine_p95",
                "threshold": threshold, "batches": len(subset), "spike_batches": int(spike.sum()),
                "mean_abs_prompt_delta_spike": float(prompt_deltas[spike].mean()),
                "mean_abs_prompt_delta_nonspike": float(prompt_deltas[~spike].mean()),
                "max_gradient_norm": float(gradients.max()),
                "batches_gradient_ratio_arm_over_u0_ge_2": sum(
                    row["gradient_ratio_arm_over_u0"] is not None
                    and row["gradient_ratio_arm_over_u0"] >= 2 for row in subset),
            })
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    args.results = args.results.resolve()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.out_dir == args.results or args.results in args.out_dir.parents:
        raise RuntimeError("output directory must be outside the read-only result tree")

    before = tree_fingerprint(args.results)
    metrics, traces = load_inputs(args.results)
    domain_pairs = paired_domains(metrics)
    arm_contrasts = all_arm_domain_contrasts(metrics)
    batch_pairs = paired_batches(traces)
    summary = mechanism_summary(traces)
    divergences = first_divergences(batch_pairs)
    association_rows = associations(batch_pairs, domain_pairs)
    window_rows = trajectory_windows(batch_pairs)
    spike_rows = gradient_spikes(batch_pairs)

    write_csv(args.out_dir / "paired_domain_metrics.csv", domain_pairs)
    write_csv(args.out_dir / "paired_arm_domain_contrasts.csv", arm_contrasts)
    write_csv(args.out_dir / "paired_batch_traces.csv", batch_pairs)
    write_csv(args.out_dir / "mechanism_summary.csv", summary)
    write_csv(args.out_dir / "first_divergence.csv", divergences)
    write_csv(args.out_dir / "trajectory_associations.csv", association_rows)
    write_csv(args.out_dir / "trajectory_windows.csv", window_rows)
    write_csv(args.out_dir / "gradient_spikes.csv", spike_rows)
    after = tree_fingerprint(args.results)
    if before != after:
        raise RuntimeError("read-only input tree changed during audit")
    audit = {
        "input": str(args.results), "input_before": before, "input_after": after,
        "domain_pairs": len(domain_pairs), "arm_domain_contrasts": len(arm_contrasts),
        "batch_pairs": len(batch_pairs),
        "metric_inputs": len(metrics), "trace_inputs": len(traces),
        "pseudo_label_correctness_reconstructable": False,
        "missing_evidence": [
            "U1-U3 per-sample logits or predictions",
            "per-sample native and effective update masks",
            "per-sample identities joined to arm outputs",
            "recorded pseudo-labels, if any were defined",
        ],
    }
    (args.out_dir / "audit_manifest.json").write_text(
        json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
