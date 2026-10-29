"""CPU-only DOCO score ablation over immutable S3/D1 caches.

Cosine is the only cached pre-routing feature score. Logit scores are retained
as post-update diagnostics and are never treated as a valid router substitute.
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
from sklearn.cluster import KMeans
from sklearn.metrics import roc_auc_score


FIFO = 512
SCORES = ("cosine_native", "normalized_sqeuclidean_control", "maxlogit", "energy")


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0]) if rows else ["status"]
    with open(path, "w", newline="", encoding="utf-8") as handle:
        out = csv.DictWriter(handle, fieldnames=fields)
        out.writeheader()
        out.writerows(rows)


def discover_s3(root):
    streams = []
    for path in sorted((root / "runs").glob("*/stream_complete.json")):
        meta = json.loads(path.read_text(encoding="utf-8"))
        if meta.get("status") != "complete":
            continue
        streams.append({"scope": "S3", "arm": "native_s3",
                        "stream": meta["stream_id"],
                        "domains": [{"index": int(x["corruption_index"]),
                                     "corruption": x["corruption"],
                                     "domain": x["domain_id"],
                                     "cache": Path(x["cache_path"])}
                                    for x in meta["domains"]]})
    return streams


def discover_d1(root, results):
    with open(results / "per_domain.csv", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    streams = []
    for arm in sorted({x["arm"] for x in rows}):
        for stream in sorted({x["stream"] for x in rows if x["arm"] == arm}):
            domains = []
            for row in sorted((x for x in rows if x["arm"] == arm and x["stream"] == stream),
                              key=lambda x: int(x["corruption_index"])):
                cache_dir = root / arm / stream / "cache"
                matches = list(cache_dir.glob("*_%s_*_cache.npz" % row["corruption"]))
                if len(matches) != 1:
                    raise RuntimeError("cache join failed: %s" % row)
                domains.append({"index": int(row["corruption_index"]),
                                "corruption": row["corruption"],
                                "domain": matches[0].stem.replace("_cache", ""),
                                "cache": matches[0]})
            streams.append({"scope": "D1", "arm": arm, "stream": stream,
                            "domains": domains})
    return streams


def cache_audit(path):
    z = np.load(path, allow_pickle=True)
    fields = set(z.files)
    return {
        "has_max_cos": "max_cos" in fields,
        "has_logits": "logits" in fields,
        "has_raw_features": any(x in fields for x in ("raw_cls", "raw_features")),
        "has_prototypes": any(x in fields for x in ("prototypes", "head_weight")),
        "has_id_mask": "id_mask" in fields,
        "has_labels": "labels" in fields,
        "route_src": ",".join(sorted(set(str(x) for x in z["route_src_per_batch"])))
        if "route_src_per_batch" in fields else "missing",
    }


def score_arrays(z):
    max_cos = torch.from_numpy(z["max_cos"].astype(np.float32))
    cosine = ((1 - max_cos) * 100).numpy().astype(np.float32)
    sq = (2 * (1 - max_cos)).numpy().astype(np.float32)
    logits = z["logits"].astype(np.float32)
    maxlogit = (-np.max(logits, axis=1)).astype(np.float32)
    energy = (-np.logaddexp.reduce(logits.astype(np.float64), axis=1)).astype(np.float32)
    return {
        "cosine_native": cosine,
        "normalized_sqeuclidean_control": sq,
        "maxlogit": maxlogit,
        "energy": energy,
    }


def metric(labels, predicted):
    true_id = labels >= 0
    ood = ~true_id
    fr = float(np.mean(~predicted[true_id]))
    fa = float(np.mean(predicted[ood]))
    return {"fr_s": fr, "fa_u": fa,
            "balanced_accuracy": 1 - 0.5 * (fr + fa),
            "admission_rate": float(predicted.mean()),
            "admitted_n": int(predicted.sum())}


def replay_score(labels, scores, batch_idx):
    pool = deque(maxlen=FIFO)
    predictions = []
    start = time.perf_counter()
    for batch in sorted(set(int(x) for x in batch_idx)):
        current = scores[batch_idx == batch]
        pool.extend(current)
        values = np.asarray(pool)
        model = KMeans(n_clusters=2, random_state=0, n_init=10).fit(values.reshape(-1, 1))
        clusters = model.predict(current.reshape(-1, 1))
        id_cluster = int(np.argmin(model.cluster_centers_.ravel()))
        predictions.append(clusters == id_cluster)
    predicted = np.concatenate(predictions)
    return metric(labels, predicted), predicted, time.perf_counter() - start


def replay_score_fast_1d(labels, scores, batch_idx):
    """Exact 1D two-cluster minimum-SSE replay for alternate score scales."""
    pool = deque(maxlen=FIFO)
    predictions = []
    start = time.perf_counter()
    for batch in sorted(set(int(x) for x in batch_idx)):
        current = scores[batch_idx == batch]
        pool.extend(current)
        values = np.sort(np.asarray(pool, dtype=np.float64))
        n = len(values)
        prefix = np.concatenate(([0.0], np.cumsum(values)))
        prefix_sq = np.concatenate(([0.0], np.cumsum(values * values)))
        splits = np.arange(1, n)
        left_n, right_n = splits, n - splits
        left_sse = prefix_sq[splits] - prefix[splits] ** 2 / left_n
        right_sum = prefix[-1] - prefix[splits]
        right_sse = (prefix_sq[-1] - prefix_sq[splits]) - right_sum ** 2 / right_n
        split = int(splits[np.argmin(left_sse + right_sse)])
        threshold = (values[split - 1] + values[split]) / 2.0
        predictions.append(current <= threshold)
    predicted = np.concatenate(predictions)
    return metric(labels, predicted), predicted, time.perf_counter() - start


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--s3-root", type=Path, required=True)
    parser.add_argument("--d1-root", type=Path, required=True)
    parser.add_argument("--d1-results", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    streams = discover_s3(args.s3_root) + discover_d1(args.d1_root, args.d1_results)
    results, audits, failures = [], [], []
    for stream in streams:
        for domain in stream["domains"]:
            z = np.load(domain["cache"], allow_pickle=True)
            labels = z["labels"]
            batch_idx = z["batch_idx"]
            arrays = score_arrays(z)
            base_audit = cache_audit(domain["cache"])
            audits.append({"scope": stream["scope"], "arm": stream["arm"],
                           "stream": stream["stream"], "domain": domain["domain"],
                           "source": str(domain["cache"]), **base_audit})
            cosine_metrics, cosine_predicted, cosine_runtime = replay_score(
                labels, arrays["cosine_native"], batch_idx)
            for name, scores in arrays.items():
                auc = float(roc_auc_score(labels < 0, scores))
                if name == "cosine_native":
                    metrics, predicted, runtime = cosine_metrics, cosine_predicted, cosine_runtime
                elif name == "normalized_sqeuclidean_control":
                    metrics, predicted, runtime = metric(labels, cosine_predicted), cosine_predicted, 0.0
                else:
                    metrics, predicted, runtime = replay_score_fast_1d(labels, scores, batch_idx)
                row = {"scope": stream["scope"], "arm": stream["arm"],
                       "stream": stream["stream"], "domain": domain["domain"],
                       "corruption_index": domain["index"], "corruption": domain["corruption"],
                       "score": name, "auroc_route": auc,
                       "score_known_mean": float(scores[labels >= 0].mean()),
                       "score_known_std": float(scores[labels >= 0].std()),
                       "score_unknown_mean": float(scores[labels < 0].mean()),
                       "score_unknown_std": float(scores[labels < 0].std()),
                       "runtime_s": runtime,
                       "parity_vs_recorded": ""}
                row.update(metrics)
                results.append(row)
                if name == "cosine_native":
                    recorded = z["id_mask"].astype(bool)
                    row["parity_vs_recorded"] = float(np.mean(predicted == recorded))
                    if not np.array_equal(predicted, recorded):
                        failures.append({"scope": stream["scope"], "arm": stream["arm"],
                                         "stream": stream["stream"], "domain": domain["domain"],
                                         "failure": "cosine replay mask not exact",
                                         "agreement": row["parity_vs_recorded"]})
    write_csv(args.out_dir / "per_domain.csv", results)
    write_csv(args.out_dir / "cache_audit.csv", audits)
    write_csv(args.out_dir / "parity_failures.csv", failures)
    macro = []
    keys = sorted(set((r["scope"], r["arm"], r["stream"], r["score"])
                      for r in results))
    for key in keys:
        subset = [r for r in results if tuple(r[x] for x in ("scope", "arm", "stream", "score")) == key]
        row = {x: key[i] for i, x in enumerate(("scope", "arm", "stream", "score"))}
        for field in ("auroc_route", "fr_s", "fa_u", "balanced_accuracy",
                      "admission_rate", "runtime_s"):
            row[field] = float(np.mean([float(r[field]) for r in subset]))
        row["n_domains"] = len(subset)
        macro.append(row)
    write_csv(args.out_dir / "macro.csv", macro)
    summary = {"streams": len(streams), "domains": len(audits),
               "scores": SCORES, "fifo": FIFO,
               "raw_euclidean_status": "unavailable: raw features and prototype matrix absent",
               "cache_feature_availability": {
                   "max_cos": "available",
                   "logits": "available but final/post-update output",
                   "raw_features": "unavailable",
                   "prototypes": "unavailable",
               },
               "parity_failure_count": len(failures)}
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
