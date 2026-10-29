"""Evaluate scores from the isolated pre-update capture on CPU only."""
from __future__ import annotations

import argparse
import csv
import time
from collections import deque
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import roc_auc_score


def metric(labels, predicted):
    true_id = labels >= 0
    ood = ~true_id
    fr = float(np.mean(~predicted[true_id]))
    fa = float(np.mean(predicted[ood]))
    return fr, fa, 1 - 0.5 * (fr + fa), float(predicted.mean())


def replay(labels, scores, batch_ids):
    pool = deque(maxlen=512)
    preds = []
    start = time.perf_counter()
    for batch in sorted(set(int(x) for x in batch_ids)):
        current = scores[batch_ids == batch]
        pool.extend(current)
        km = KMeans(n_clusters=2, random_state=0, n_init=10).fit(
            np.asarray(pool).reshape(-1, 1))
        clusters = km.predict(current.reshape(-1, 1))
        preds.append(clusters == int(np.argmin(km.cluster_centers_.ravel())))
    predicted = np.concatenate(preds)
    fr, fa, bal, admission = metric(labels, predicted)
    return {"auroc_route": float(roc_auc_score(labels < 0, scores)),
            "fr_s": fr, "fa_u": fa, "balanced_accuracy": bal,
            "admission_rate": admission,
            "runtime_s": time.perf_counter() - start,
            "predicted": predicted}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--capture-dir", type=Path, required=True)
    parser.add_argument("--out-csv", type=Path, required=True)
    args = parser.parse_args()
    arrays = [np.load(p, allow_pickle=True) for p in sorted(args.capture_dir.glob("batch_*.npz"))]
    if len(arrays) != 3:
        raise RuntimeError("expected exactly 3 capture batches")
    labels = np.concatenate([z["labels"] for z in arrays])
    batch_ids = np.concatenate([np.full(len(z["labels"]), i, dtype=np.int32)
                                for i, z in enumerate(arrays)])
    head = np.concatenate([z["head_weight"] for z in arrays], axis=0)
    routed = np.concatenate([z["routed_cls"] for z in arrays], axis=0)
    raw = np.concatenate([z["raw_routing_cls"] for z in arrays], axis=0)
    logits = np.concatenate([z["pre_routed_logits"] for z in arrays], axis=0)
    recorded = np.concatenate([z["id_mask"] for z in arrays]).astype(bool)
    scores = {
        "cosine_native": np.concatenate([z["ood_score"] for z in arrays]).astype(np.float32),
        "normalized_sqeuclidean": np.empty(len(labels), dtype=np.float32),
        "raw_euclidean": np.empty(len(labels), dtype=np.float32),
        "maxlogit": -np.max(logits, axis=1),
        "energy": -np.logaddexp.reduce(logits.astype(np.float64), axis=1),
    }
    # Each batch has the same frozen head in this smoke; use its first copy.
    prototypes = head[:1000]
    u = routed / np.maximum(np.linalg.norm(routed, axis=1, keepdims=True), 1e-12)
    v = prototypes / np.maximum(np.linalg.norm(prototypes, axis=1, keepdims=True), 1e-12)
    cosine = np.max(u @ v.T, axis=1)
    scores["normalized_sqeuclidean"] = 2 * (1 - cosine)
    raw_dist = np.sqrt(((raw[:, None, :] - prototypes[None, :, :]) ** 2).sum(axis=2))
    scores["raw_euclidean"] = raw_dist.min(axis=1)

    rows = []
    for name, score in scores.items():
        out = replay(labels, np.asarray(score, dtype=np.float64), batch_ids)
        row = {"score": name, **{k: v for k, v in out.items() if k != "predicted"}}
        if name == "cosine_native":
            row["parity_vs_native_mask"] = float(np.mean(out["predicted"] == recorded))
        else:
            row["parity_vs_native_mask"] = ""
        row["known_mean"] = float(score[labels >= 0].mean())
        row["unknown_mean"] = float(score[labels < 0].mean())
        rows.append(row)
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_csv, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(rows)


if __name__ == "__main__":
    main()
