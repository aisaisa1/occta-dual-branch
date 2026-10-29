"""CPU-only chronological clustering ablation for S3 and D1 caches.

The script replays cached one-dimensional DOCO scores batch by batch. It does
not load a model, import the runner, use CUDA, or mutate any source artifact.
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import time
from collections import Counter, deque
from pathlib import Path

import numpy as np
import torch
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture


FIFO_SIZE = 512
METHODS = ("original_kmeans_k2", "gmm_k2", "gmm_bic_k1_4", "hdbscan_1d")
HDBSCAN_AVAILABLE = importlib.util.find_spec("hdbscan") is not None


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0]) if rows else ["scope", "method", "status"]
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def load_s3_streams(s3_root):
    streams = []
    for complete in sorted((s3_root / "runs").glob("*/stream_complete.json")):
        meta = json.loads(complete.read_text(encoding="utf-8"))
        if meta.get("status") != "complete":
            continue
        domains = []
        for item in meta["domains"]:
            domains.append({
                "index": int(item["corruption_index"]),
                "corruption": item["corruption"],
                "domain": item["domain_id"],
                "cache": Path(item["cache_path"]),
            })
        streams.append({"scope": "S3", "stream": meta["stream_id"],
                        "arm": "native_s3", "domains": domains})
    return streams


def load_d1_streams(d1_root, d1_results):
    with open(d1_results / "per_domain.csv", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    streams = []
    for arm in sorted({r["arm"] for r in rows}):
        for stream in sorted({r["stream"] for r in rows if r["arm"] == arm}):
            selected = [r for r in rows if r["arm"] == arm and r["stream"] == stream]
            domains = []
            for row in sorted(selected, key=lambda r: int(r["corruption_index"])):
                cache_dir = d1_root / arm / stream / "cache"
                matches = list(cache_dir.glob("*_%s_*_cache.npz" % row["corruption"]))
                if len(matches) != 1:
                    raise RuntimeError("D1 cache join failed: %s" % row)
                domains.append({
                    "index": int(row["corruption_index"]),
                    "corruption": row["corruption"],
                    "domain": matches[0].stem.replace("_cache", ""),
                    "cache": matches[0],
                })
            streams.append({"scope": "D1", "stream": stream, "arm": arm,
                            "domains": domains})
    return streams


def labels_metrics(labels, predicted_id):
    true_id = labels >= 0
    ood = ~true_id
    fr_s = float(np.mean(~predicted_id[true_id]))
    fa_u = float(np.mean(predicted_id[ood]))
    return {
        "fr_s": fr_s,
        "fa_u": fa_u,
        "balanced_accuracy": 1.0 - 0.5 * (fr_s + fa_u),
        "admission_rate": float(np.mean(predicted_id)),
        "admitted_n": int(np.sum(predicted_id)),
    }


def oracle_threshold(labels, scores):
    """Label-informed diagnostic upper bound; never used by replay methods."""
    true_id = labels >= 0
    order = np.argsort(scores, kind="mergesort")
    ordered_scores = scores[order]
    ordered_id = true_id[order].astype(np.int64)
    ordered_ood = (~true_id[order]).astype(np.int64)
    id_cum = np.cumsum(ordered_id)
    ood_cum = np.cumsum(ordered_ood)
    n_id = max(1, int(true_id.sum()))
    n_ood = max(1, int((~true_id).sum()))
    fr_s = (n_id - id_cum) / n_id
    fa_u = ood_cum / n_ood
    balanced = 1.0 - 0.5 * (fr_s + fa_u)
    best = int(np.argmax(balanced))
    return {
        "threshold": float(ordered_scores[best]),
        "fr_s": float(fr_s[best]),
        "fa_u": float(fa_u[best]),
        "balanced_accuracy": float(balanced[best]),
        "admission_rate": float((id_cum[best] + ood_cum[best]) / len(labels)),
    }


def map_clusters_to_id(labels, scores, cluster_labels, centers):
    """Map without target labels: the lowest OOD-score cluster is ID."""
    if isinstance(centers, dict):
        means = {int(k): float(v) for k, v in centers.items()}
    else:
        means = {int(i): float(value) for i, value in enumerate(np.asarray(centers))}
    means = {cluster: value for cluster, value in means.items()
             if np.any(cluster_labels == cluster)}
    id_cluster = min(means, key=means.get)
    return cluster_labels == id_cluster, id_cluster, means


def fit_gmm(scores, kind):
    if kind == "gmm_k2":
        model = GaussianMixture(n_components=2, random_state=0,
                                n_init=1, reg_covar=1e-6, max_iter=100)
        model.fit(scores.reshape(-1, 1))
        labels = model.predict(scores.reshape(-1, 1))
        return labels, model.means_.reshape(-1), 2, None
    best = None
    failures = []
    for k in range(1, 5):
        try:
            model = GaussianMixture(n_components=k, random_state=0,
                                    n_init=1, reg_covar=1e-6, max_iter=100)
            model.fit(scores.reshape(-1, 1))
            item = (float(model.bic(scores.reshape(-1, 1))), model, k)
            if best is None or item[0] < best[0]:
                best = item
        except Exception as exc:  # diagnostic failure, continue with feasible K
            failures.append("K%d:%s" % (k, type(exc).__name__))
    if best is None:
        raise RuntimeError("all GMM BIC fits failed: " + ",".join(failures))
    model, k = best[1], best[2]
    return model.predict(scores.reshape(-1, 1)), model.means_.reshape(-1), k, failures


def fit_method(pool, current_scores, method):
    values = np.asarray(pool)
    current = np.asarray(current_scores)
    if method == "original_kmeans_k2":
        model = KMeans(n_clusters=2, random_state=0, n_init=10).fit(values.reshape(-1, 1))
        clusters = model.predict(current.reshape(-1, 1))
        predicted, id_cluster, means = map_clusters_to_id(None, current, clusters,
                                                           model.cluster_centers_.ravel())
        return predicted, {"selected_k": 2, "id_cluster": id_cluster,
                           "component_means": means, "failure": ""}
    if method in ("gmm_k2", "gmm_bic_k1_4"):
        clusters, centers, selected_k, failures = fit_gmm(values, method)
        # Re-fit prediction model is needed because fit_gmm only returns labels.
        if method == "gmm_k2":
            model = GaussianMixture(n_components=2, random_state=0, n_init=1,
                                    reg_covar=1e-6, max_iter=100).fit(values.reshape(-1, 1))
            current_clusters = model.predict(current.reshape(-1, 1))
            centers = model.means_.ravel()
        else:
            model = GaussianMixture(n_components=selected_k, random_state=0,
                                    n_init=1, reg_covar=1e-6, max_iter=100).fit(values.reshape(-1, 1))
            current_clusters = model.predict(current.reshape(-1, 1))
            centers = model.means_.ravel()
        if selected_k == 1:
            predicted = np.ones(len(current), dtype=bool)  # label-free no-separation fallback
            id_cluster = 0
            means = {0: float(centers[0])}
        else:
            predicted, id_cluster, means = map_clusters_to_id(
                None, current, current_clusters, centers)
        return predicted, {"selected_k": selected_k, "id_cluster": id_cluster,
                           "component_means": means,
                           "failure": ";".join(failures or [])}
    if method == "hdbscan_1d":
        try:
            import hdbscan  # type: ignore
        except ImportError:
            raise RuntimeError("unavailable: hdbscan is not installed")
        model = hdbscan.HDBSCAN(min_cluster_size=32, min_samples=8,
                                allow_single_cluster=True).fit(values.reshape(-1, 1))
        clusters = model.labels_
        valid = clusters >= 0
        if valid.sum() == 0 or len(set(clusters[valid])) < 2:
            return np.ones(len(current), dtype=bool), -1, {"failure": "single/no cluster"}
        # HDBSCAN has no stable predict without prediction_data; use the nearest
        # cluster mean, still label-free and causal with respect to the pool.
        means = {int(c): float(values[clusters == c].mean()) for c in set(clusters) if c >= 0}
        current_clusters = np.array([
            min(means, key=lambda c: abs(float(x) - means[c])) for x in current
        ])
        predicted, id_cluster, means = map_clusters_to_id(
            None, current, current_clusters, means)
        return predicted, {"selected_k": len(means), "id_cluster": id_cluster,
                           "component_means": means, "failure": ""}
    raise ValueError(method)


def replay_stream(stream):
    results, parity, score_audit, oracle_rows, failures = [], [], [], [], []
    active_methods = METHODS if HDBSCAN_AVAILABLE else METHODS[:-1]
    if not HDBSCAN_AVAILABLE:
        failures.append({"scope": stream["scope"], "arm": stream["arm"],
                         "stream": stream["stream"], "domain": "",
                         "method": "hdbscan_1d", "batch": "",
                         "failure": "unavailable: hdbscan is not installed"})
    pool = deque(maxlen=FIFO_SIZE)
    method_state = {m: {"selected_k": Counter(), "failures": Counter(),
                        "runtime_s": 0.0} for m in METHODS}
    for domain in stream["domains"]:
        z = np.load(domain["cache"], allow_pickle=True)
        labels = z["labels"]
        # Match native Torch float32 arithmetic exactly, but on CPU only.
        max_cos = torch.from_numpy(z["max_cos"].astype(np.float32))
        scores = ((1 - max_cos) * 100).numpy()
        original = z["id_mask"].astype(bool)
        batch_idx = z["batch_idx"]
        oracle = oracle_threshold(labels, scores)
        domain_predictions = {m: [] for m in active_methods}
        domain_runtime = {m: 0.0 for m in active_methods}
        for batch in sorted(set(int(x) for x in batch_idx)):
            current = scores[batch_idx == batch]
            # Preserve numpy scalar dtype: native DOCO's deque receives the
            # float32 values directly, and sklearn parity depends on it.
            pool.extend(current)
            for method in active_methods:
                start = time.perf_counter()
                try:
                    predicted, info = fit_method(pool, current, method)
                    elapsed = time.perf_counter() - start
                    domain_runtime[method] += elapsed
                    domain_predictions[method].append(predicted)
                    state = method_state[method]
                    state["runtime_s"] += elapsed
                    if "selected_k" in info:
                        state["selected_k"][str(info["selected_k"])] += 1
                    if info.get("failure"):
                        state["failures"][info["failure"]] += 1
                except Exception as exc:
                    failures.append({"scope": stream["scope"], "arm": stream["arm"],
                                     "stream": stream["stream"], "domain": domain["domain"],
                                     "method": method, "batch": batch,
                                     "failure": str(exc)})
                    domain_predictions[method].append(np.ones(len(current), dtype=bool))
                    method_state[method]["failures"][str(exc)] += 1
        for method in active_methods:
            predicted = np.concatenate(domain_predictions[method])
            metrics = labels_metrics(labels, predicted)
            row = {"scope": stream["scope"], "arm": stream["arm"],
                   "stream": stream["stream"], "domain": domain["domain"],
                   "corruption_index": domain["index"], "corruption": domain["corruption"],
                   "method": method, "runtime_s": domain_runtime[method],
                   "parity_vs_original": ""}
            row.update(metrics)
            results.append(row)
        score_audit.append({"scope": stream["scope"], "arm": stream["arm"],
                            "stream": stream["stream"], "domain": domain["domain"],
                            "corruption_index": domain["index"],
                            "score_min": float(scores.min()),
                            "score_max": float(scores.max()),
                            "score_mean": float(scores.mean()),
                            "score_std": float(scores.std()),
                            "fifo_size": FIFO_SIZE,
                            "fifo_final_size": min(FIFO_SIZE, len(pool)),
                            "n_batches": int(len(set(batch_idx)))})
        oracle_rows.append({"scope": stream["scope"], "arm": stream["arm"],
                            "stream": stream["stream"], "domain": domain["domain"],
                            "corruption_index": domain["index"],
                            "oracle_threshold": oracle["threshold"],
                            "fr_s": oracle["fr_s"], "fa_u": oracle["fa_u"],
                            "balanced_accuracy": oracle["balanced_accuracy"],
                            "admission_rate": oracle["admission_rate"]})
        original_metrics = labels_metrics(labels, original)
        # parity is recomputed by exact batch chronology, not just aggregate masks.
        orig_replay = np.concatenate(domain_predictions["original_kmeans_k2"])
        parity.append({"scope": stream["scope"], "arm": stream["arm"],
                       "stream": stream["stream"], "domain": domain["domain"],
                       "exact_mask_equal": bool(np.array_equal(orig_replay, original)),
                       "agreement": float(np.mean(orig_replay == original)),
                       "original_fr_s": original_metrics["fr_s"],
                       "replay_fr_s": labels_metrics(labels, orig_replay)["fr_s"],
                       "original_fa_u": original_metrics["fa_u"],
                       "replay_fa_u": labels_metrics(labels, orig_replay)["fa_u"]})
    return results, parity, score_audit, oracle_rows, failures, method_state


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--s3-root", type=Path, required=True)
    parser.add_argument("--d1-root", type=Path, required=True)
    parser.add_argument("--d1-results", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    streams = load_s3_streams(args.s3_root) + load_d1_streams(args.d1_root, args.d1_results)
    all_results, all_parity, all_score_audit, all_oracle, all_failures = [], [], [], [], []
    method_state = {m: {"selected_k": Counter(), "failures": Counter(), "runtime_s": 0.0}
                    for m in METHODS}
    for stream in streams:
        results, parity, score_audit, oracle, failures, state = replay_stream(stream)
        all_results.extend(results)
        all_parity.extend(parity)
        all_score_audit.extend(score_audit)
        all_oracle.extend(oracle)
        all_failures.extend(failures)
        for method in METHODS:
            method_state[method]["runtime_s"] += state[method]["runtime_s"]
            method_state[method]["selected_k"].update(state[method]["selected_k"])
            method_state[method]["failures"].update(state[method]["failures"])
    write_csv(args.out_dir / "per_domain.csv", all_results)
    write_csv(args.out_dir / "kmeans_parity.csv", all_parity)
    write_csv(args.out_dir / "score_fifo_audit.csv", all_score_audit)
    write_csv(args.out_dir / "oracle_threshold_diagnostic.csv", all_oracle)
    write_csv(args.out_dir / "failure_cases.csv", all_failures)
    macro = []
    for key in sorted(set((r["scope"], r["arm"], r["stream"], r["method"])
                          for r in all_results)):
        subset = [r for r in all_results if tuple(r[x] for x in ("scope", "arm", "stream", "method")) == key]
        row = {x: key[i] for i, x in enumerate(("scope", "arm", "stream", "method"))}
        for metric in ("fr_s", "fa_u", "balanced_accuracy", "admission_rate",
                       "admitted_n", "runtime_s"):
            row[metric] = float(np.mean([float(r[metric]) for r in subset]))
        row["n_domains"] = len(subset)
        macro.append(row)
    write_csv(args.out_dir / "macro.csv", macro)
    parity_ok = all(x["exact_mask_equal"] for x in all_parity)
    summary = {
        "streams": len(streams), "domains": len(all_parity),
        "methods": METHODS, "fifo_size": FIFO_SIZE,
        "hdbscan_available": False,
        "kmeans_parity_exact_all_domains": parity_ok,
        "kmeans_parity_min_agreement": min(x["agreement"] for x in all_parity),
        "method_state": {
            m: {"runtime_s": v["runtime_s"],
                "selected_k": dict(v["selected_k"]),
                "failures": dict(v["failures"])}
            for m, v in method_state.items()
        },
        "failure_count": len(all_failures),
        "scope_note": "S3 native caches and all six D1 arms; all replays are chronological per stream.",
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
