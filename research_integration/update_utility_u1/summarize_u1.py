"""Create U1 arm deltas from a completed, immutable pilot result tree."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path


METRICS = ("known_acc", "energy_auroc", "H_E", "mean_selected_count", "mean_native_count")
STREAM_DOMAINS = {
    "imagenet_c": 15,
    "laion_c": 6,
}


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, required=True)
    args = parser.parse_args()
    with open(args.results / "domain_metrics.csv", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 84:
        raise RuntimeError(f"expected 84 domain rows, found {len(rows)}")

    stream_for_position = ["imagenet_c"] * 60 + ["laion_c"] * 24
    indexed = {}
    for stream, row in zip(stream_for_position, rows):
        key = (stream, row["domain"], row["arm"])
        if key in indexed:
            raise RuntimeError(f"duplicate row: {key}")
        indexed[key] = row

    deltas = []
    aggregates = defaultdict(lambda: defaultdict(list))
    for stream, domain, arm in indexed:
        row = indexed[(stream, domain, arm)]
        for metric in METRICS:
            aggregates[(stream, arm)][metric].append(float(row[metric]))
        if arm == "U0":
            continue
        baseline = indexed[(stream, domain, "U0")]
        item = {"stream": stream, "domain": domain, "arm": arm, "baseline": "U0"}
        for metric in METRICS:
            item[f"delta_{metric}"] = float(row[metric]) - float(baseline[metric])
        deltas.append(item)

    expected = sum(STREAM_DOMAINS.values()) * 3
    if len(deltas) != expected:
        raise RuntimeError(f"expected {expected} delta rows, found {len(deltas)}")
    write_csv(args.results / "arm_deltas.csv", deltas)

    summary = {}
    for stream in STREAM_DOMAINS:
        summary[stream] = {}
        for arm in ("U0", "U1", "U2", "U3"):
            values = aggregates[(stream, arm)]
            summary[stream][arm] = {
                metric: sum(values[metric]) / len(values[metric]) for metric in METRICS
            }
            if arm != "U0":
                summary[stream][arm]["delta_vs_U0"] = {
                    metric: summary[stream][arm][metric] - summary[stream]["U0"][metric]
                    for metric in METRICS
                }
    (args.results / "stream_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
