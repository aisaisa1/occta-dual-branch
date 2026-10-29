"""CPU-only C2 diagnostic: local-support routing assignment rules for DOCO.

Replays cached S3 routing scores chronologically and compares native centroid
assignment (reference) against local-support assignment rules computed from the
same native KMeans K=2 clustering of the FIFO pool:

  native_centroid        km.predict -> smaller-center cluster is ID (native)
  nearest_member_k1      assign by cluster of nearest pool member (self excluded)
  knn_mean_k3 / k5       assign by smaller mean distance to k nearest members
  edge_midpoint          threshold at midpoint between cluster edges
  quantile_edge_q90_q10  threshold at midpoint of robust cluster-edge quantiles

Contract mirrored from imagenet/method/doco.py:94-113:
  ood_scores = (1 - max_cos) * 100 in torch float32;
  deque(maxlen=fifo).extend(current) BEFORE the KMeans fit (so the current
  batch is inside the fit set); KMeans(n_clusters=2, random_state=0,
  n_init=10); flip when cluster_centers_[0] > cluster_centers_[1]; id_mask is
  cluster 0 after the flip, i.e. the smaller-center cluster (argmin center).

This script loads no model, uses no CUDA, and mutates no source artifact. S3
discovery / metric helpers are imported from the C1 ablation
(research_integration/clustering_ablation/run_ablation.py). Ground-truth labels
are used ONLY for evaluation metrics and control diagnostics; they are never
used by any assignment rule, cluster mapping, or arm selection. Every arm and
every GO/NO-GO gate constant below is fixed a priori: nothing is tuned on any
test stream, and the primary arm is pre-registered (not picked from results).

Outputs land under research_integration/clustering_c2/ only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
from sklearn.cluster import KMeans
from sklearn.metrics import roc_auc_score

from research_integration.clustering_ablation.run_ablation import (
    labels_metrics,
    load_s3_streams,
    oracle_threshold,
    write_csv,
)

DEFAULT_S3_ROOT = Path(r"D:\DOCO_CONTINUAL_ROUTING_AUDIT")
DEFAULT_OUT = Path(__file__).resolve().parent / "results" / "c2_001"

# ---------------------------------------------------------------------------
# Fixed a priori design (never tuned on any stream)
# ---------------------------------------------------------------------------
FIFO_SIZES = (128, 512, 1024)          # 512 = native; others are sensitivity
NATIVE_FIFO = 512
ARMS = (
    "native_centroid",
    "nearest_member_k1",
    "knn_mean_k3",
    "knn_mean_k5",
    "edge_midpoint",
    "quantile_edge_q90_q10",
)
PRIMARY_ARM = "knn_mean_k3"            # pre-registered primary local-support arm
KNN_K = {"knn_mean_k3": 3, "knn_mean_k5": 5}
QUANTILE_Q = (0.90, 0.10)              # (upper edge of ID cluster, lower edge of OOD)
SKEW_MIN_FRAC = 0.15                   # a cluster share below this counts as skewed
# Pre-registered GO/NO-GO gate for the PRIMARY arm on S3 (all_domains subset).
# Every condition must hold to return GO; otherwise NO-GO.
GATE = {
    "parity_exact_frac_min": 0.992,        # reference arm vs recorded native mask
    "pool_hash_match_frac_min": 0.992,     # reconstructed FIFO vs boundary_log sha256
    "macro_balacc_delta_min": 0.005,       # >= +0.5 pp balanced accuracy vs native
    "macro_fa_u_delta_max": 0.010,         # FA_U must not worsen by more than +1.0 pp
    "recovery_precision_pooled_min": 0.50,  # newly admitted set must be majority S
    "recovery_recall_pooled_min": 0.05,     # recover >= 5% of native false rejections
    "positive_delta_domain_frac_min": 0.50,  # gain must be widespread, not a few domains
}


def benchmark_of(stream_id):
    for prefix in ("imagenet_c_", "laion_c_"):
        if stream_id.startswith(prefix):
            return prefix[:-1], stream_id[len(prefix):]
    return "unknown", stream_id


def score_arrays(max_cos):
    """Exact native score arithmetic, CPU only (torch float32, doco.py:112)."""
    x = torch.from_numpy(np.asarray(max_cos).astype(np.float32))
    return ((1 - x) * 100).numpy()


def pool_sha256(pool):
    """Mirror continual_common.pool_array + _hash_arr (float64, native order)."""
    arr = np.asarray(list(pool), dtype=np.float64)
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def load_boundary_pool_hashes(stream_dir):
    """post_domain ood_pool_sha256 keyed by corruption_index (verification only)."""
    path = Path(stream_dir) / "boundary_log.jsonl"
    if not path.exists():
        return {}
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row.get("phase") == "post_domain":
            out[int(row["corruption_index"])] = row["snapshot"].get("ood_pool_sha256")
    return out


# ---------------------------------------------------------------------------
# Assignment rules (label-free; past + current pool scores only, no future)
# ---------------------------------------------------------------------------
def knn_mean_mask(pool_values, pool_clusters, current, id_cluster, self_idx, k):
    """Smaller mean distance to the k nearest same-cluster members; ties -> ID.

    The sample's own pool entry is excluded (self_idx) so a point never
    supports itself. Clusters with fewer than k members use all members.
    """
    n = len(current)
    other_cluster = 1 - id_cluster
    means = {}
    for cluster in (id_cluster, other_cluster):
        idx = np.flatnonzero(pool_clusters == cluster)
        if idx.size == 0:                       # impossible for KMeans K=2; guard
            means[cluster] = np.full(n, np.inf)
            continue
        sub = pool_values[idx]
        dist = np.abs(sub[np.newaxis, :] - current[:, np.newaxis])   # n x m_c
        dist[idx[np.newaxis, :] == self_idx[:, np.newaxis]] = np.inf  # drop self
        dist.sort(axis=1)
        valid = np.isfinite(dist).sum(axis=1)
        kk = np.maximum(np.minimum(k, valid), 1)
        csum = np.cumsum(np.where(np.isfinite(dist), dist, 0.0), axis=1)
        total = np.take_along_axis(csum, (kk - 1)[:, None], axis=1).ravel()
        means[cluster] = np.divide(
            total, kk, out=np.full(n, np.inf), where=valid > 0)
    return means[id_cluster] <= means[other_cluster]


def assign_batch(model, pool_values, pool_clusters, centers, current,
                 id_cluster, arms):
    """Apply the requested arms to one batch.

    Returns (masks, stats, rule_times). stats describes this batch's pool
    geometry (used by controls); rule_times attributes wall time per arm and
    excludes the shared KMeans fit.
    """
    n = len(current)
    m = len(pool_values)
    if m < n:
        raise RuntimeError("pool shorter than current batch")
    self_idx = np.arange(m - n, m)              # current batch occupies the tail
    is_id_member = pool_clusters == id_cluster
    low = pool_values[is_id_member]
    high = pool_values[~is_id_member]
    if low.size == 0 or high.size == 0:
        raise RuntimeError("KMeans produced an empty cluster")

    edge_thr = (float(low.max()) + float(high.min())) / 2.0
    q_lo = float(np.quantile(low, QUANTILE_Q[0]))
    q_hi = float(np.quantile(high, QUANTILE_Q[1]))
    quant_thr = (q_lo + q_hi) / 2.0
    stats = {
        "edge_thr": edge_thr,
        "quant_thr": quant_thr,
        "quant_overlap": bool(q_lo > q_hi),
        "centroid_thr": (float(centers.min()) + float(centers.max())) / 2.0,
        "min_cluster_frac": min(int(low.size), int(high.size)) / float(m),
        "gap": float(high.min() - low.max()),
    }

    masks, times = {}, {}
    if "native_centroid" in arms:
        t0 = time.perf_counter()
        masks["native_centroid"] = (
            model.predict(current.reshape(-1, 1)) == id_cluster)
        times["native_centroid"] = time.perf_counter() - t0
    if "nearest_member_k1" in arms:
        t0 = time.perf_counter()
        d = np.abs(pool_values[np.newaxis, :] - current[:, np.newaxis])
        d[np.arange(n), self_idx] = np.inf      # exclude self (no self-neighbor)
        nn = np.argmin(d, axis=1)
        masks["nearest_member_k1"] = pool_clusters[nn] == id_cluster
        times["nearest_member_k1"] = time.perf_counter() - t0
        stats["zero_neighbor_frac"] = float(np.mean(d[np.arange(n), nn] == 0))
    for arm, k in KNN_K.items():
        if arm in arms:
            t0 = time.perf_counter()
            masks[arm] = knn_mean_mask(
                pool_values, pool_clusters, current, id_cluster, self_idx, k)
            times[arm] = time.perf_counter() - t0
    if "edge_midpoint" in arms:
        t0 = time.perf_counter()
        masks["edge_midpoint"] = current <= edge_thr
        times["edge_midpoint"] = time.perf_counter() - t0
    if "quantile_edge_q90_q10" in arms:
        t0 = time.perf_counter()
        masks["quantile_edge_q90_q10"] = current <= quant_thr
        times["quantile_edge_q90_q10"] = time.perf_counter() - t0
    return masks, stats, times


# ---------------------------------------------------------------------------
# Threshold diagnostics (is each rule a single threshold in 1D?)
# ---------------------------------------------------------------------------
def threshold_audit(scores, mask):
    """A 1D rule that is a pure threshold admits a contiguous score prefix."""
    if mask.all() or (~mask).all():
        return {"single_threshold": True, "n_score_flips": 0,
                "effective_threshold": ""}
    max_adm = float(scores[mask].max())
    min_rej = float(scores[~mask].min())
    order = np.argsort(scores, kind="mergesort")
    seq = mask[order]
    flips = int(np.count_nonzero(np.diff(seq.astype(np.int8))))
    return {
        "single_threshold": bool(max_adm <= min_rej),
        "n_score_flips": flips,
        "effective_threshold": (max_adm + min_rej) / 2.0
        if max_adm <= min_rej else "",
    }


# ---------------------------------------------------------------------------
# Evaluation metrics (ground truth: evaluation only, never routing)
# ---------------------------------------------------------------------------
def recovery_metrics(labels, predicted, reference):
    """Recovery of shifted-known plus newly admitted unknowns vs a native mask."""
    true_id = labels >= 0
    recovered = int(np.sum(true_id & ~reference & predicted))
    new_unknown = int(np.sum((~true_id) & ~reference & predicted))
    native_fn = int(np.sum(true_id & ~reference))
    denom = recovered + new_unknown
    return {
        "recovered_shifted_known": recovered,
        "newly_admitted_unknowns": new_unknown,
        "recovery_precision": (recovered / denom) if denom else 0.0,
        "recovery_recall": (recovered / native_fn) if native_fn else 0.0,
        "native_fn_n": native_fn,
    }


def pearson(x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.size < 3 or x.std() == 0 or y.std() == 0:
        return ""
    return float(np.corrcoef(x, y)[0, 1])


# ---------------------------------------------------------------------------
# One chronological pass over all streams (one FIFO deque per stream, as native)
# ---------------------------------------------------------------------------
def replay_all(streams, fifo_sizes, arms):
    out = {"per_domain": [], "parity": [], "controls": [], "threshold": [],
           "sensitivity": [], "oracle": [], "failures": []}
    agree = {}          # (scope, arm_a, arm_b) -> [agree, total]
    full = set(arms) == set(ARMS)

    for stream in streams:
        benchmark, ood_dataset = benchmark_of(stream["stream"])
        boundary = load_boundary_pool_hashes(stream["stream_dir"])
        pools = {size: deque(maxlen=size) for size in fifo_sizes}
        pool_labels = deque(maxlen=NATIVE_FIFO)   # evaluation-only contamination

        for domain in stream["domains"]:
            z = np.load(domain["cache"], allow_pickle=False)
            labels = z["labels"]
            scores = score_arrays(z["max_cos"])
            recorded = z["id_mask"].astype(bool)
            batch_idx = z["batch_idx"]
            batches = sorted(set(int(x) for x in batch_idx))
            n_batches = len(batches)

            preds = {size: {arm: [] for arm in arms} for size in fifo_sizes}
            rule_time = {arm: 0.0 for arm in arms}
            fit_time = 0.0
            stats512 = {"unknown_frac": [], "min_cluster_frac": [], "gap": [],
                        "edge_thr": [], "quant_thr": [], "centroid_thr": [],
                        "zero_nn": [], "quant_overlap": 0}
            try:
                for batch in batches:
                    sel = batch_idx == batch
                    current = scores[sel]
                    if NATIVE_FIFO in fifo_sizes:
                        pool_labels.extend(labels[sel] < 0)
                    for size in fifo_sizes:
                        pools[size].extend(current)   # extend BEFORE fit (native)
                        values = np.asarray(list(pools[size]))
                        t0 = time.perf_counter()
                        km = KMeans(n_clusters=2, random_state=0,
                                    n_init=10).fit(values.reshape(-1, 1))
                        fit_time += time.perf_counter() - t0
                        centers = km.cluster_centers_.ravel()
                        id_cluster = int(np.argmin(centers))
                        masks, stats, times = assign_batch(
                            km, values, km.labels_, centers, current,
                            id_cluster, arms)
                        for arm in arms:
                            preds[size][arm].append(masks[arm])
                            if size == NATIVE_FIFO:
                                rule_time[arm] += times[arm]
                        if size == NATIVE_FIFO:
                            stats512["unknown_frac"].append(
                                float(np.mean(pool_labels)))
                            stats512["min_cluster_frac"].append(
                                stats["min_cluster_frac"])
                            stats512["gap"].append(stats["gap"])
                            stats512["edge_thr"].append(stats["edge_thr"])
                            stats512["quant_thr"].append(stats["quant_thr"])
                            stats512["centroid_thr"].append(stats["centroid_thr"])
                            stats512["zero_nn"].append(
                                stats.get("zero_neighbor_frac", 0.0))
                            if stats["quant_overlap"]:
                                stats512["quant_overlap"] += 1
            except Exception as exc:
                out["failures"].append({
                    "scope": stream["scope"], "benchmark": benchmark,
                    "stream": stream["stream"], "domain": domain["domain"],
                    "arm": "", "batch": "",
                    "failure": "%s: %s" % (type(exc).__name__, exc)})
                continue

            masks512 = {arm: np.concatenate(preds[NATIVE_FIFO][arm])
                        for arm in arms}
            native_replay = masks512["native_centroid"]
            parity_exact = bool(np.array_equal(native_replay, recorded))
            parity_agreement = float(np.mean(native_replay == recorded))
            pool_hash_recorded = boundary.get(domain["index"])
            pool_hash_replay = pool_sha256(pools[NATIVE_FIFO])
            pool_hash_match = ("" if pool_hash_recorded is None
                               else bool(pool_hash_recorded == pool_hash_replay))

            native_metrics = labels_metrics(labels, recorded)
            oracle = oracle_threshold(labels, scores)
            auroc = float(roc_auc_score((labels >= 0).astype(np.int8), scores))
            gap = np.asarray(stats512["gap"])

            out["parity"].append({
                "scope": stream["scope"], "benchmark": benchmark,
                "ood_dataset": ood_dataset, "stream": stream["stream"],
                "domain": domain["domain"], "corruption_index": domain["index"],
                "exact_mask_equal": parity_exact, "agreement": parity_agreement,
                "recorded_fr_s": native_metrics["fr_s"],
                "replay_fr_s": labels_metrics(labels, native_replay)["fr_s"],
                "recorded_fa_u": native_metrics["fa_u"],
                "replay_fa_u": labels_metrics(labels, native_replay)["fa_u"],
                "recorded_balanced_accuracy": native_metrics["balanced_accuracy"],
                "replay_balanced_accuracy": labels_metrics(
                    labels, native_replay)["balanced_accuracy"],
                "pool_len_end": len(pools[NATIVE_FIFO]),
                "pool_hash_recorded": pool_hash_recorded or "",
                "pool_hash_replay": pool_hash_replay,
                "pool_hash_match": pool_hash_match,
                "n_batches": n_batches,
            })
            out["oracle"].append({
                "scope": stream["scope"], "benchmark": benchmark,
                "stream": stream["stream"], "domain": domain["domain"],
                "corruption_index": domain["index"],
                "oracle_threshold": oracle["threshold"], "fr_s": oracle["fr_s"],
                "fa_u": oracle["fa_u"],
                "balanced_accuracy": oracle["balanced_accuracy"],
                "admission_rate": oracle["admission_rate"],
            })
            out["controls"].append({
                "scope": stream["scope"], "benchmark": benchmark,
                "ood_dataset": ood_dataset, "stream": stream["stream"],
                "domain": domain["domain"],
                "corruption_index": domain["index"],
                "pool_unknown_frac_mean": float(np.mean(stats512["unknown_frac"])),
                "pool_unknown_frac_max": float(np.max(stats512["unknown_frac"])),
                "min_cluster_frac_mean": float(np.mean(
                    stats512["min_cluster_frac"])),
                "frac_batches_skewed": float(np.mean(
                    np.asarray(stats512["min_cluster_frac"]) < SKEW_MIN_FRAC)),
                "gap_mean": float(np.mean(gap)), "gap_min": float(np.min(gap)),
                "frac_batches_gap_zero": float(np.mean(gap == 0)),
                "mean_abs_edge_minus_centroid": float(np.mean(np.abs(
                    np.asarray(stats512["edge_thr"])
                    - np.asarray(stats512["centroid_thr"])))),
                "mean_abs_quant_minus_centroid": float(np.mean(np.abs(
                    np.asarray(stats512["quant_thr"])
                    - np.asarray(stats512["centroid_thr"])))),
                "quant_overlap_frac": stats512["quant_overlap"] / float(n_batches),
                "recorded_fr_s": native_metrics["fr_s"],
                "recorded_fa_u": native_metrics["fa_u"],
                "recorded_balanced_accuracy": native_metrics["balanced_accuracy"],
                "oracle_balanced_accuracy": oracle["balanced_accuracy"],
                "auroc_route": auroc,
            })

            edge_mask = masks512.get("edge_midpoint", native_replay)
            zero_nn_mean = float(np.mean(stats512["zero_nn"]))
            for arm in arms:
                pred = masks512[arm]
                metrics = labels_metrics(labels, pred)
                rec = recovery_metrics(labels, pred, recorded)
                ta = threshold_audit(scores, pred)
                row = {
                    "scope": stream["scope"], "benchmark": benchmark,
                    "ood_dataset": ood_dataset, "stream": stream["stream"],
                    "domain": domain["domain"],
                    "corruption_index": domain["index"],
                    "corruption": domain["corruption"], "arm": arm,
                    "n_samples": int(labels.size), "n_batches": n_batches,
                    "runtime_rule_s": rule_time[arm],
                    "kmeans_fit_s_shared": fit_time,
                    "parity_exact_vs_recorded": (
                        parity_exact if arm == "native_centroid" else ""),
                    "agreement_vs_recorded": float(np.mean(pred == recorded)),
                    "agree_with_native_centroid": float(
                        np.mean(pred == native_replay)),
                    "agree_with_edge_midpoint": float(np.mean(pred == edge_mask)),
                    "single_threshold": ta["single_threshold"],
                    "n_score_flips": ta["n_score_flips"],
                    "auroc_route": auroc,
                }
                row.update(metrics)
                row.update(rec)
                row.update({
                    "delta_fr_s": metrics["fr_s"] - native_metrics["fr_s"],
                    "delta_fa_u": metrics["fa_u"] - native_metrics["fa_u"],
                    "delta_balanced_accuracy": (
                        metrics["balanced_accuracy"]
                        - native_metrics["balanced_accuracy"]),
                    "zero_neighbor_frac": (
                        zero_nn_mean if arm == "nearest_member_k1" else ""),
                })
                out["per_domain"].append(row)

                thr_row = {
                    "scope": stream["scope"], "stream": stream["stream"],
                    "domain": domain["domain"],
                    "corruption_index": domain["index"], "arm": arm,
                    "single_threshold": ta["single_threshold"],
                    "n_score_flips": ta["n_score_flips"],
                    "effective_threshold": ta["effective_threshold"],
                    "mean_batch_centroid_thr": float(np.mean(
                        stats512["centroid_thr"])),
                    "mean_batch_edge_thr": float(np.mean(stats512["edge_thr"])),
                    "mean_batch_quant_thr": float(np.mean(stats512["quant_thr"])),
                    "quant_overlap_frac": (
                        stats512["quant_overlap"] / float(n_batches)
                        if arm == "quantile_edge_q90_q10" else ""),
                }
                out["threshold"].append(thr_row)

                if full:
                    for size in fifo_sizes:
                        pm = np.concatenate(preds[size][arm])
                        sm = labels_metrics(labels, pm)
                        out["sensitivity"].append({
                            "fifo_size": size, "benchmark": benchmark,
                            "stream": stream["stream"],
                            "domain": domain["domain"], "arm": arm,
                            "fr_s": sm["fr_s"], "fa_u": sm["fa_u"],
                            "balanced_accuracy": sm["balanced_accuracy"],
                            "admission_rate": sm["admission_rate"],
                            "agreement_vs_recorded": float(
                                np.mean(pm == recorded)),
                            "exact_vs_recorded": (
                                bool(np.array_equal(pm, recorded))
                                if arm == "native_centroid" else ""),
                        })

            if full:
                for i, a in enumerate(ARMS):
                    for b in ARMS[i + 1:]:
                        for scope_key in ("ALL", benchmark):
                            cell = agree.setdefault((scope_key, a, b), [0, 0])
                            cell[0] += int(np.sum(masks512[a] == masks512[b]))
                            cell[1] += int(masks512[a].size)

            del preds, masks512, native_replay

    return out, agree


# ---------------------------------------------------------------------------
# Per-batch threshold audit (the correct degeneracy test in 1D)
# ---------------------------------------------------------------------------
def batch_audit(streams):
    """Within-batch threshold/equivalence audit at the native FIFO size.

    threshold_audit.csv asks whether ONE global threshold explains an entire
    domain; every arm fails that test because the native clustering (and its
    threshold) is re-fit per batch, so threshold drift across batches is
    confounded with rule geometry. This phase instead holds the pool and the
    clustering fixed inside a single batch: with the pool and clustering held
    fixed inside one batch, is each arm's decision a contiguous prefix of the
    batch scores (i.e. a threshold in 1D), and how closely do arms agree inside
    each batch? Labels are not loaded here at all.
    """
    result = {"per_domain": [], "pairs": [], "failures": []}
    pooled = {arm: {"batches": 0, "single": 0, "exact": 0, "agree_sum": 0.0}
              for arm in ARMS}
    pair_pooled = {}

    for stream in streams:
        benchmark, ood_dataset = benchmark_of(stream["stream"])
        pool = deque(maxlen=NATIVE_FIFO)
        for domain in stream["domains"]:
            z = np.load(domain["cache"], allow_pickle=False)
            scores = score_arrays(z["max_cos"])
            batch_idx = z["batch_idx"]
            batches = sorted(set(int(x) for x in batch_idx))
            acc = {arm: {"single": 0, "flips": [], "eff": [], "agree": [],
                         "exact": 0} for arm in ARMS}
            eff_native = []            # native effective threshold per batch
            centroid_thr = []          # centroid midpoint per batch
            pair_acc = {(a, b): {"agree": [], "exact": 0}
                        for i, a in enumerate(ARMS)
                        for b in ARMS[i + 1:]}
            n_batches = 0
            try:
                for batch in batches:
                    sel = batch_idx == batch
                    current = scores[sel]
                    pool.extend(current)            # extend BEFORE fit (native)
                    values = np.asarray(list(pool))
                    km = KMeans(n_clusters=2, random_state=0,
                                n_init=10).fit(values.reshape(-1, 1))
                    centers = km.cluster_centers_.ravel()
                    id_cluster = int(np.argmin(centers))
                    masks, stats, _ = assign_batch(
                        km, values, km.labels_, centers, current,
                        id_cluster, ARMS)
                    n_batches += 1
                    centroid_thr.append(stats["centroid_thr"])
                    for arm, m in masks.items():
                        ta = threshold_audit(current, m)
                        eff = (float(ta["effective_threshold"])
                               if ta["effective_threshold"] != "" else None)
                        acc[arm]["single"] += int(ta["single_threshold"])
                        acc[arm]["flips"].append(ta["n_score_flips"])
                        acc[arm]["eff"].append(eff)
                        if arm == "native_centroid":
                            eff_native.append(eff)
                        agree = float(np.mean(m == masks["native_centroid"]))
                        acc[arm]["agree"].append(agree)
                        exact = int(np.array_equal(
                            m, masks["native_centroid"]))
                        acc[arm]["exact"] += exact
                        pooled[arm]["batches"] += 1
                        pooled[arm]["single"] += int(ta["single_threshold"])
                        pooled[arm]["exact"] += exact
                        pooled[arm]["agree_sum"] += agree
                    for i, a in enumerate(ARMS):
                        for b in ARMS[i + 1:]:
                            a_val = float(np.mean(masks[a] == masks[b]))
                            e_val = int(np.array_equal(masks[a], masks[b]))
                            pair_acc[(a, b)]["agree"].append(a_val)
                            pair_acc[(a, b)]["exact"] += e_val
                            pp = pair_pooled.setdefault(
                                (a, b), {"batches": 0, "agree_sum": 0.0,
                                         "exact": 0})
                            pp["batches"] += 1
                            pp["agree_sum"] += a_val
                            pp["exact"] += e_val
            except Exception as exc:
                result["failures"].append({
                    "scope": stream["scope"], "stream": stream["stream"],
                    "domain": domain["domain"],
                    "failure": "%s: %s" % (type(exc).__name__, exc)})
                continue
            if n_batches == 0:
                continue

            for arm in ARMS:
                a = acc[arm]
                diffs = [abs(e - en) for e, en in zip(a["eff"], eff_native)
                         if e is not None and en is not None]
                defined = [e for e in a["eff"] if e is not None]
                result["per_domain"].append({
                    "scope": stream["scope"], "benchmark": benchmark,
                    "ood_dataset": ood_dataset, "stream": stream["stream"],
                    "domain": domain["domain"],
                    "corruption_index": domain["index"], "arm": arm,
                    "n_batches": n_batches,
                    "frac_batches_single_threshold": a["single"] / n_batches,
                    "mean_flips_within_batch": float(np.mean(a["flips"])),
                    "max_flips_within_batch": int(np.max(a["flips"])),
                    "mean_within_batch_agreement_vs_native": float(
                        np.mean(a["agree"])),
                    "frac_batches_exact_vs_native": a["exact"] / n_batches,
                    "mean_effective_threshold": (
                        float(np.mean(defined)) if defined else ""),
                    "mean_abs_thr_diff_vs_native_batch_thr": (
                        float(np.mean(diffs)) if diffs else ""),
                    "mean_batch_centroid_thr": float(np.mean(centroid_thr)),
                })
            for (a, b), pa in pair_acc.items():
                result["pairs"].append({
                    "scope": stream["scope"], "benchmark": benchmark,
                    "stream": stream["stream"], "domain": domain["domain"],
                    "corruption_index": domain["index"],
                    "arm_a": a, "arm_b": b, "n_batches": n_batches,
                    "mean_within_batch_agreement": float(
                        np.mean(pa["agree"])),
                    "min_within_batch_agreement": float(np.min(pa["agree"])),
                    "frac_batches_exact": pa["exact"] / n_batches,
                })

    result["pooled"] = {
        "arm": {arm: {
            "batches": c["batches"],
            "frac_batches_single_threshold": (
                c["single"] / c["batches"] if c["batches"] else None),
            "frac_batches_exact_vs_native": (
                c["exact"] / c["batches"] if c["batches"] else None),
            "mean_within_batch_agreement_vs_native": (
                c["agree_sum"] / c["batches"] if c["batches"] else None),
        } for arm, c in pooled.items()},
        "pair": {"%s vs %s" % (a, b): {
            "batches": c["batches"],
            "mean_within_batch_agreement": (
                c["agree_sum"] / c["batches"] if c["batches"] else None),
            "frac_batches_exact": (
                c["exact"] / c["batches"] if c["batches"] else None),
        } for (a, b), c in pair_pooled.items()},
    }
    return result


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------
def aggregate_macro(per_domain, parity_ok, level):
    """level: 'all' | 'benchmark' | 'stream'. Two subsets: all + parity matched."""
    if level == "all":
        scopes = [("ALL", None, None)]
    elif level == "benchmark":
        scopes = [("benchmark", b, None) for b in
                  sorted({r["benchmark"] for r in per_domain})]
    else:
        scopes = [("stream", None, s) for s in
                  sorted({r["stream"] for r in per_domain})]

    metrics = ("fr_s", "fa_u", "balanced_accuracy", "admission_rate",
               "admitted_n", "delta_fr_s", "delta_fa_u",
               "delta_balanced_accuracy", "runtime_rule_s")
    rows = []
    groups = []
    for kind, bench, stream_id in scopes:
        base = per_domain
        if kind == "benchmark":
            base = [r for r in base if r["benchmark"] == bench]
        elif kind == "stream":
            base = [r for r in base if r["stream"] == stream_id]
        stream_bench = ""
        if kind == "stream":
            stream_bench = next(
                (r["benchmark"] for r in base if r["stream"] == stream_id), "")
        for subset in ("all_domains", "parity_matched"):
            sub_base = base
            if subset == "parity_matched":
                sub_base = [r for r in base
                            if (r["stream"], r["domain"]) in parity_ok]
            group_rows = []
            for arm in ARMS:
                sub = [r for r in sub_base if r["arm"] == arm]
                if not sub:
                    continue
                row = {
                    "level": level,
                    "scope": (bench if kind == "benchmark"
                              else stream_id if kind == "stream" else "ALL"),
                    "benchmark": bench or stream_bench, "arm": arm,
                    "subset": subset, "n_domains": len(sub),
                }
                for m in metrics:
                    row[m] = float(np.mean([float(r[m]) for r in sub]))
                recovered = int(sum(r["recovered_shifted_known"] for r in sub))
                new_unknown = int(sum(r["newly_admitted_unknowns"] for r in sub))
                fn = int(sum(r["native_fn_n"] for r in sub))
                row["recovered_shifted_known_sum"] = recovered
                row["newly_admitted_unknowns_sum"] = new_unknown
                row["native_fn_sum"] = fn
                row["recovery_precision_pooled"] = (
                    recovered / (recovered + new_unknown)
                    if recovered + new_unknown else 0.0)
                row["recovery_recall_pooled"] = (
                    recovered / fn if fn else 0.0)
                row["delta_balanced_accuracy_vs_native"] = 0.0
                row["delta_fa_u_vs_native"] = 0.0
                row["delta_fr_s_vs_native"] = 0.0
                row["delta_admission_rate_vs_native"] = 0.0
                group_rows.append(row)
            nat = next((r for r in group_rows
                        if r["arm"] == "native_centroid"), None)
            if nat is not None:
                for row in group_rows:
                    if row["arm"] == "native_centroid":
                        continue
                    for m in ("balanced_accuracy", "fa_u", "fr_s",
                              "admission_rate"):
                        row["delta_%s_vs_native" % m] = row[m] - nat[m]
            rows.extend(group_rows)
            groups.append((kind, bench, stream_id, subset, group_rows))
    return rows


def build_agreement_rows(agree):
    return [{"scope": scope, "arm_a": a, "arm_b": b,
             "agreement": same / total if total else "",
             "exact_equal": bool(same == total), "n_samples": total}
            for (scope, a, b), (same, total) in sorted(agree.items())]


def build_controls_correlations(controls, per_domain):
    factors = ("pool_unknown_frac_mean", "min_cluster_frac_mean",
               "frac_batches_skewed", "gap_mean", "frac_batches_gap_zero",
               "mean_abs_edge_minus_centroid", "mean_abs_quant_minus_centroid",
               "quant_overlap_frac")
    metrics = ("delta_balanced_accuracy", "delta_fa_u", "delta_fr_s")
    by_domain = {(r["stream"], r["domain"]): r for r in controls}
    rows = []
    for factor in factors:
        for arm in ARMS:
            for metric in metrics:
                xs, ys = [], []
                for r in per_domain:
                    if r["arm"] != arm:
                        continue
                    c = by_domain.get((r["stream"], r["domain"]))
                    if c is None:
                        continue
                    xs.append(float(c[factor]))
                    ys.append(float(r[metric]))
                rows.append({"control": factor, "arm": arm, "metric": metric,
                             "pearson_r": pearson(xs, ys), "n_domains": len(xs)})
    return rows


def aggregate_sensitivity(sensitivity):
    rows = []
    for size in FIFO_SIZES:
        sub_all = [r for r in sensitivity if r["fifo_size"] == size]
        if not sub_all:
            continue
        for bench in ["ALL"] + sorted({r["benchmark"] for r in sub_all}):
            base = sub_all if bench == "ALL" else [
                r for r in sub_all if r["benchmark"] == bench]
            for arm in ARMS:
                sub = [r for r in base if r["arm"] == arm]
                if not sub:
                    continue
                nat = [r for r in base if r["arm"] == "native_centroid"]
                nat_bal = float(np.mean([r["balanced_accuracy"] for r in nat])) \
                    if nat else 0.0
                row = {"fifo_size": size,
                       "level": "all" if bench == "ALL" else "benchmark",
                       "scope": bench, "arm": arm, "n_domains": len(sub)}
                for m in ("fr_s", "fa_u", "balanced_accuracy",
                          "admission_rate", "agreement_vs_recorded"):
                    row[m] = float(np.mean([float(r[m]) for r in sub]))
                row["delta_balanced_accuracy_vs_native"] = (
                    row["balanced_accuracy"] - nat_bal)
                row["exact_domains"] = (
                    sum(1 for r in sub if r["exact_vs_recorded"] is True)
                    if arm == "native_centroid" else "")
                rows.append(row)
    return rows


def evaluate_gate(primary_macro, parity_rows):
    n = len(parity_rows)
    exact = sum(1 for p in parity_rows if p["exact_mask_equal"] is True)
    hashed = sum(1 for p in parity_rows if p["pool_hash_match"] is True)
    values = {
        "parity_exact_frac_min": (exact / n if n else 0.0),
        "pool_hash_match_frac_min": (hashed / n if n else 0.0),
        "macro_balacc_delta_min": primary_macro["delta_balanced_accuracy"],
        "macro_fa_u_delta_max": primary_macro["delta_fa_u"],
        "recovery_precision_pooled_min": primary_macro["recovery_precision_pooled"],
        "recovery_recall_pooled_min": primary_macro["recovery_recall_pooled"],
        "positive_delta_domain_frac_min": primary_macro["positive_delta_domain_frac"],
    }
    checks = {}
    for name, required in GATE.items():
        value = values[name]
        ok = (value <= required) if name == "macro_fa_u_delta_max" \
            else (value >= required)
        checks[name] = {"value": value, "required": required, "pass": bool(ok)}
    verdict = "GO" if all(c["pass"] for c in checks.values()) else "NO-GO"
    return verdict, checks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--s3-root", type=Path, default=DEFAULT_S3_ROOT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--phase", choices=("parity", "full", "batchaudit"),
                        default="full")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # --- prerequisite checks: never assume artifacts exist -----------------
    inputs = {"s3_root": str(args.s3_root), "streams": [],
              "n_domains": 0, "n_caches": 0, "n_boundary_logs": 0,
              "missing": []}
    if not args.s3_root.exists():
        inputs["missing"].append("s3_root missing: %s" % args.s3_root)
        print(json.dumps(inputs, indent=2))
        raise SystemExit(2)
    streams = load_s3_streams(args.s3_root)
    for s in streams:
        s["stream_dir"] = str(args.s3_root / "runs" / s["stream"])
        if (args.s3_root / "runs" / s["stream"] / "boundary_log.jsonl").exists():
            inputs["n_boundary_logs"] += 1
        inputs["n_domains"] += len(s["domains"])
        for d in s["domains"]:
            if d["cache"].exists():
                inputs["n_caches"] += 1
            else:
                inputs["missing"].append(str(d["cache"]))
        inputs["streams"].append(s["stream"])
    if not streams:
        inputs["missing"].append("no complete stream_complete.json found")
    if inputs["missing"]:
        print(json.dumps(inputs, indent=2))
        raise SystemExit(2)

    env = {"python": platform.python_version(), "platform": platform.platform(),
           "numpy": np.__version__, "torch": torch.__version__,
           "sklearn": __import__("sklearn").__version__,
           "cuda_used": False}

    if args.phase == "batchaudit":
        t0 = time.perf_counter()
        ba = batch_audit(streams)
        elapsed = time.perf_counter() - t0
        write_csv(args.out_dir / "batch_audit_per_domain.csv",
                  ba["per_domain"])
        write_csv(args.out_dir / "batch_agreement_pairs.csv", ba["pairs"])
        summary = {
            "phase": "batchaudit", "elapsed_s": elapsed, "env": env,
            "inputs": inputs, "arms": list(ARMS), "fifo_size": NATIVE_FIFO,
            "n_domains": len({(r["stream"], r["domain"])
                              for r in ba["per_domain"]}),
            "n_batches": ba["pooled"]["arm"]["native_centroid"]["batches"],
            "note": "Per-batch audit: pool and clustering held fixed inside a "
                    "batch; threshold_audit applied to each batch's scores "
                    "separately. The domain-level threshold_audit.csv instead "
                    "tests ONE global threshold across re-fit batches and is "
                    "confounded by per-batch threshold drift (expected to fail "
                    "for every arm). Labels are never loaded in this phase.",
            "pooled": ba["pooled"],
            "failure_count": len(ba["failures"]),
            "failures": ba["failures"][:50],
        }
        (args.out_dir / "summary_batch_audit.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8")
        print(json.dumps(summary, indent=2))
        return

    arms = ("native_centroid",) if args.phase == "parity" else ARMS
    sizes = (NATIVE_FIFO,) if args.phase == "parity" else FIFO_SIZES

    t0 = time.perf_counter()
    out, agree = replay_all(streams, sizes, arms)
    elapsed = time.perf_counter() - t0

    write_csv(args.out_dir / "parity_reference.csv", out["parity"])

    if args.phase == "parity":
        summary = {
            "phase": "parity", "elapsed_s": elapsed, "env": env,
            "inputs": inputs, "arms": list(arms), "fifo_size": NATIVE_FIFO,
            "n_domains": len(out["parity"]),
            "exact_domains": sum(1 for p in out["parity"]
                                 if p["exact_mask_equal"]),
            "min_agreement": min((p["agreement"] for p in out["parity"]),
                                 default=None),
            "nonexact": [{"domain": p["domain"], "agreement": p["agreement"]}
                         for p in out["parity"] if not p["exact_mask_equal"]],
            "pool_hash_match_domains": sum(
                1 for p in out["parity"] if p["pool_hash_match"] is True),
            "pool_hash_unavailable": sum(
                1 for p in out["parity"] if p["pool_hash_match"] == ""),
            "pool_hash_mismatch_domains": [p["domain"] for p in out["parity"]
                                           if p["pool_hash_match"] is False],
            "failures": out["failures"],
            "contract": "extend-then-fit FIFO replay; KMeans(2, random_state=0,"
                        " n_init=10); smaller-center cluster = ID; pool sha256"
                        " over float64 array vs S3 boundary_log",
        }
        (args.out_dir / "summary_parity.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8")
        print(json.dumps(summary, indent=2))
        return

    # --- full phase outputs ------------------------------------------------
    write_csv(args.out_dir / "per_domain.csv", out["per_domain"])
    write_csv(args.out_dir / "threshold_audit.csv", out["threshold"])
    write_csv(args.out_dir / "controls_per_domain.csv", out["controls"])
    write_csv(args.out_dir / "oracle_headroom.csv", out["oracle"])
    write_csv(args.out_dir / "failure_cases.csv", out["failures"])

    parity_ok = {(p["stream"], p["domain"]) for p in out["parity"]
                 if p["exact_mask_equal"]}
    macro_rows = []
    for level in ("all", "benchmark", "stream"):
        macro_rows.extend(aggregate_macro(out["per_domain"], parity_ok, level))
    write_csv(args.out_dir / "macro.csv", macro_rows)
    write_csv(args.out_dir / "agreement_matrix.csv", build_agreement_rows(agree))
    write_csv(args.out_dir / "controls_correlations.csv",
              build_controls_correlations(out["controls"], out["per_domain"]))
    write_csv(args.out_dir / "fifo_sensitivity.csv",
              aggregate_sensitivity(out["sensitivity"]))

    # --- pre-registered primary arm aggregate for the gate -----------------
    prim = [r for r in out["per_domain"] if r["arm"] == PRIMARY_ARM]
    rec = int(sum(r["recovered_shifted_known"] for r in prim))
    new_u = int(sum(r["newly_admitted_unknowns"] for r in prim))
    fn_total = int(sum(r["native_fn_n"] for r in prim))
    primary_macro = {
        "arm": PRIMARY_ARM, "subset": "all_domains", "n_domains": len(prim),
        "delta_balanced_accuracy": float(np.mean(
            [r["delta_balanced_accuracy"] for r in prim])),
        "delta_fa_u": float(np.mean([r["delta_fa_u"] for r in prim])),
        "delta_fr_s": float(np.mean([r["delta_fr_s"] for r in prim])),
        "recovery_precision_pooled": (rec / (rec + new_u)
                                      if rec + new_u else 0.0),
        "recovery_recall_pooled": (rec / fn_total if fn_total else 0.0),
        "positive_delta_domain_frac": float(np.mean(
            [r["delta_balanced_accuracy"] > 0 for r in prim])),
        "recovered_sum": rec, "new_unknown_sum": new_u, "native_fn_sum": fn_total,
    }
    verdict, checks = evaluate_gate(primary_macro, out["parity"])

    summary = {
        "phase": "full", "elapsed_s": elapsed, "env": env, "inputs": inputs,
        "arms": list(ARMS), "primary_arm": PRIMARY_ARM,
        "primary_arm_rationale": "pre-registered local-support estimator "
                                 "(mean distance to 3 nearest cluster members)",
        "fifo_sizes": list(FIFO_SIZES), "native_fifo": NATIVE_FIFO,
        "quantile_q": list(QUANTILE_Q), "gate_constants": GATE,
        "gate_checks": checks, "verdict": verdict,
        "primary_macro": primary_macro,
        "n_domains": len(out["parity"]),
        "n_samples": int(sum(r["n_samples"] for r in out["per_domain"]
                             if r["arm"] == "native_centroid")),
        "parity": {
            "exact_domains": sum(1 for p in out["parity"]
                                 if p["exact_mask_equal"]),
            "min_agreement": min((p["agreement"] for p in out["parity"]),
                                 default=None),
            "pool_hash_match_domains": sum(
                1 for p in out["parity"] if p["pool_hash_match"] is True),
            "pool_hash_mismatch_domains": [p["domain"] for p in out["parity"]
                                           if p["pool_hash_match"] is False],
            "nonexact": [{"domain": p["domain"], "agreement": p["agreement"]}
                         for p in out["parity"] if not p["exact_mask_equal"]],
        },
        "threshold_rules": {
            "rows_total": len(out["threshold"]),
            "single_threshold_all": all(r["single_threshold"]
                                        for r in out["threshold"]),
            "rows_with_flips_gt1": sum(1 for r in out["threshold"]
                                       if r["n_score_flips"] > 1),
        },
        "auroc_note": "auroc_route is computed from cached max_cos only; it is "
                      "identical for every arm, so no arm changes ranking and "
                      "no AUROC improvement is claimed. Arms differ only in the "
                      "decision rule (threshold placement).",
        "labels_note": "ground truth used only for evaluation metrics and "
                       "control diagnostics; never for routing or arm selection.",
        "runtime": {
            "total_s": elapsed,
            "rule_s_by_arm": {arm: float(sum(
                r["runtime_rule_s"] for r in out["per_domain"]
                if r["arm"] == arm)) for arm in ARMS},
            "kmeans_fit_s_shared": float(sum(
                r["kmeans_fit_s_shared"] for r in out["per_domain"]
                if r["arm"] == "native_centroid")),
        },
        "failure_count": len(out["failures"]),
        "failures": out["failures"][:50],
        "outputs": sorted(p.name for p in args.out_dir.iterdir()),
    }
    (args.out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
