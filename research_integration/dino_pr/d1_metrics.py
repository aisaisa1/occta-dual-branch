"""D1 metrics: per-domain routing and output scores, then plan §8.3 aggregation.

Domain level (computed once per domain while the stream runs):
  routing — FR_S, FA_U, balanced accuracy, purity, AUROC_route (continuous
            pre-update max-cosine), from ``continual_common.routing_metrics``;
  output  — known-class accuracy, AUROC_out over four scores (negative entropy,
            MaxLogit, logsumexp/energy, MSP) and the harmonic mean H for each,
            with H-energy as the primary score (plan §8).

Aggregation level (offline, CPU): macro mean of domains inside a stream, macro of
streams per benchmark, mean of the two benchmarks; paired deltas for the required
D1 readings; preregistered pilot gate K-5.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

SCORE_NAMES = ("energy", "entropy", "maxlogit", "msp")


def _ensure_iopath():
    import importlib.util
    import sys
    if importlib.util.find_spec("iopath") is None:
        # Pure-Python fallback only, appended last so the running env wins.
        sys.path.append(
            r"C:\Users\s2\cl try\DOCO\reproduction_setup\.runtime\mamba\envs\doco\Lib\site-packages"
        )


def ood_scores(logits):
    """Four native-family OOD scores, all oriented so larger means more ID-like."""
    logits = np.asarray(logits, dtype=np.float64)
    shifted = logits - logits.max(axis=1, keepdims=True)
    logsumexp = np.log(np.exp(shifted).sum(axis=1)) + logits.max(axis=1)
    probs = np.exp(shifted)
    probs /= probs.sum(axis=1, keepdims=True)
    entropy = -(probs * np.log(np.clip(probs, 1e-30, None))).sum(axis=1)
    return {
        "energy": logsumexp,
        "entropy": -entropy,
        "maxlogit": logits.max(axis=1),
        "msp": probs.max(axis=1),
    }


def output_metrics(labels, logits):
    from sklearn.metrics import roc_auc_score

    labels = np.asarray(labels)
    true_id = (labels >= 0).astype(int)
    id_sel = true_id == 1
    n_id = int(id_sel.sum())
    n_ood = int((~id_sel).sum())
    if n_id == 0:
        raise ValueError("Output metrics need at least one known-class sample")

    logits = np.asarray(logits, dtype=np.float64)
    acc = float((logits[id_sel].argmax(1) == labels[id_sel]).mean())
    out = {
        "id_acc": acc,
        "n_id": n_id,
        "n_ood": n_ood,
        "auroc": {},
        "h_score": {},
    }
    scores = ood_scores(logits)
    for name in SCORE_NAMES:
        score = scores[name]
        if n_ood == 0:
            auc = None
        else:
            try:
                auc = float(roc_auc_score(true_id, score))
            except ValueError:
                auc = None
        out["auroc"][name] = auc
        if auc is None:
            out["h_score"][name] = None
        else:
            denom = acc + auc
            out["h_score"][name] = (2.0 * acc * auc / denom) if denom > 1e-8 else 0.0
    out["energy_per_sample_mean"] = float(scores["energy"].mean())
    return out


def domain_metrics(result, max_cos=None):
    """Combined routing + output metrics for one domain result dict.

    Routing comes from the proven S3 definitions; output scores are recomputed
    here so all four OOD scores and their H values come from one place.
    """
    _ensure_iopath()
    import continual_common as U

    labels = np.asarray(result["labels"])
    logits = np.asarray(result["logits"])
    id_mask = np.asarray(result["id_mask"]).astype(int)
    if max_cos is None:
        max_cos = result.get("max_cos")
    combined = U.routing_metrics(labels, id_mask, max_cos, logits)
    keep = ("n_total", "n_id", "n_ood", "tn", "fp", "fn", "tp", "fr_s", "fa_u",
            "fr_s_rate", "fa_u_rate", "balanced_accuracy", "purity", "routing_auroc")
    routing = {key: combined.get(key) for key in keep}
    return {
        "routing": routing,
        "output": output_metrics(labels, logits),
    }


def flatten_domain(arm, stream_id, corruption_index, corruption, metrics, runtime=None):
    row = {
        "arm": arm,
        "stream": stream_id,
        "corruption_index": corruption_index,
        "corruption": corruption,
        "fr_s_rate": metrics["routing"]["fr_s_rate"],
        "fa_u_rate": metrics["routing"]["fa_u_rate"],
        "balanced_accuracy": metrics["routing"]["balanced_accuracy"],
        "purity": metrics["routing"]["purity"],
        "auroc_route": metrics["routing"]["routing_auroc"],
        "id_acc": metrics["output"]["id_acc"],
    }
    for name in SCORE_NAMES:
        row[f"auroc_out_{name}"] = metrics["output"]["auroc"][name]
        row[f"h_{name}"] = metrics["output"]["h_score"][name]
    if runtime:
        row.update({f"runtime_{k}": v for k, v in runtime.items()})
    return row


AGG_METRICS = (
    "fr_s_rate", "fa_u_rate", "balanced_accuracy", "purity", "auroc_route",
    "id_acc",
    "auroc_out_energy", "auroc_out_entropy", "auroc_out_maxlogit", "auroc_out_msp",
    "h_energy", "h_entropy", "h_maxlogit", "h_msp",
)

# Required D1 readings (plan §4.10 "Pembacaan yang diminta").
PAIR_READINGS = (
    ("D-NRM", "V-NAT", "a_PR: DINOv2-DOCO vs native"),
    ("D-FRZ", "V-FRZ", "b_representation: DINOv2 vs native, source-only"),
    ("V-NRM", "V-NAT", "d_native_preprocessing"),
    ("D-NAT", "D-NRM", "d_dinov2_preprocessing"),
)


def mean(values):
    values = [v for v in values if v is not None]
    if not values:
        return None
    return float(sum(values) / len(values))


def load_run(run_dir):
    """Load one completed (arm, stream) run: per-domain rows + runtime."""
    run_dir = Path(run_dir)
    complete = json.loads((run_dir / "stream_complete.json").read_text(encoding="utf-8"))
    rows = []
    for entry in complete["domains"]:
        metrics_path = run_dir / (entry["domain_id"] + "_metrics.json")
        payload = json.loads(metrics_path.read_text(encoding="utf-8"))
        rows.append(flatten_domain(
            complete["arm"], complete["stream_id"],
            entry["corruption_index"], entry["corruption"],
            payload, runtime=payload.get("runtime"),
        ))
    return complete, rows


def aggregate(run_root):
    run_root = Path(run_root)
    runs, rows = {}, []
    for meta_path in sorted(run_root.glob("*/*/stream_complete.json")):
        run_dir = meta_path.parent
        arm = json.loads(meta_path.read_text(encoding="utf-8"))["arm"]
        complete, domain_rows = load_run(run_dir)
        runs[(arm, complete["stream_id"])] = complete
        rows.extend(domain_rows)

    if not rows:
        raise SystemExit(f"No completed runs under {run_root}")

    # macro of domains inside a stream
    per_stream = {}
    for row in rows:
        per_stream.setdefault((row["arm"], row["stream"]), []).append(row)
    stream_macro = {
        key: {m: mean([r[m] for r in value]) for m in AGG_METRICS}
        for key, value in per_stream.items()
    }
    # macro of streams (each stream is one benchmark)
    arms = sorted({k[0] for k in stream_macro})
    arm_macro = {}
    for arm in arms:
        stream_values = [v for (a, _s), v in stream_macro.items() if a == arm]
        arm_macro[arm] = {m: mean([sv[m] for sv in stream_values]) for m in AGG_METRICS}
        arm_macro[arm]["n_streams"] = len(stream_values)
        arm_macro[arm]["n_domains"] = len([r for r in rows if r["arm"] == arm])

    paired = []
    for left, right, label in PAIR_READINGS:
        if left not in arm_macro or right not in arm_macro:
            continue
        for metric in AGG_METRICS:
            lv, rv = arm_macro[left][metric], arm_macro[right][metric]
            paired.append({
                "reading": label, "left": left, "right": right, "metric": metric,
                "left_mean": lv, "right_mean": rv,
                "delta_pp": None if (lv is None or rv is None) else 100.0 * (lv - rv),
            })
    # adaptation gain relative to source-only (reading c)
    for adapted, frozen, label in (("D-NRM", "D-FRZ", "gain_D"),
                                   ("V-NAT", "V-FRZ", "gain_V")):
        if adapted in arm_macro and frozen in arm_macro:
            for metric in AGG_METRICS:
                av, fv = arm_macro[adapted][metric], arm_macro[frozen][metric]
                paired.append({
                    "reading": label, "left": adapted, "right": frozen, "metric": metric,
                    "left_mean": av, "right_mean": fv,
                    "delta_pp": None if (av is None or fv is None) else 100.0 * (av - fv),
                })
    for metric in AGG_METRICS:
        d = paired_delta(arm_macro, "D-NRM", "D-FRZ", metric)
        v = paired_delta(arm_macro, "V-NAT", "V-FRZ", metric)
        if d is None or v is None:
            continue
        paired.append({
            "reading": "c_adaptation_gain: (D-NRM-D-FRZ) - (V-NAT-V-FRZ)",
            "left": "D-NRM-D-FRZ", "right": "V-NAT-V-FRZ", "metric": metric,
            "left_mean": d, "right_mean": v, "delta_pp": 100.0 * (d - v),
        })

    k5 = gate_k5(arm_macro)
    return {
        "run_root": str(run_root),
        "n_runs": len(runs),
        "n_domains": len(rows),
        "per_domain": rows,
        "stream_macro": {f"{a}|{s}": v for (a, s), v in stream_macro.items()},
        "arm_macro": arm_macro,
        "paired": paired,
        "k5": k5,
    }


def paired_delta(arm_macro, left, right, metric):
    if left not in arm_macro or right not in arm_macro:
        return None
    lv, rv = arm_macro[left][metric], arm_macro[right][metric]
    if lv is None or rv is None:
        return None
    return lv - rv


def gate_k5(arm_macro):
    """K-5: AUROC_route(D-NRM) >= AUROC_route(V-NAT) + 1 pp AND ACC(D-NRM) >= ACC(V-NAT) - 1 pp."""
    if "D-NRM" not in arm_macro or "V-NAT" not in arm_macro:
        return {"status": "NOT_EVALUABLE", "reason": "D-NRM or V-NAT missing"}
    d, v = arm_macro["D-NRM"], arm_macro["V-NAT"]
    route_d, route_v = d.get("auroc_route"), v.get("auroc_route")
    acc_d, acc_v = d.get("id_acc"), v.get("id_acc")
    if None in (route_d, route_v, acc_d, acc_v):
        return {"status": "NOT_EVALUABLE", "reason": "missing auroc_route/id_acc"}
    checks = {
        "auroc_route_delta_pp": 100.0 * (route_d - route_v),
        "auroc_route_required_pp": 1.0,
        "auroc_route_pass": (route_d - route_v) >= 0.01,
        "id_acc_delta_pp": 100.0 * (acc_d - acc_v),
        "id_acc_required_pp": -1.0,
        "id_acc_pass": (acc_d - acc_v) >= -0.01,
    }
    checks["status"] = "PASS" if (checks["auroc_route_pass"] and checks["id_acc_pass"]) else "FAIL"
    return checks


def write_outputs(summary, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary_metrics.json").write_text(
        json.dumps({k: v for k, v in summary.items() if k != "per_domain"}, indent=2),
        encoding="utf-8",
    )
    rows = summary["per_domain"]
    if rows:
        fieldnames = list(rows[0].keys())
        for row in rows[1:]:
            for key in row:
                if key not in fieldnames:
                    fieldnames.append(key)
        with open(out_dir / "per_domain.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
    with open(out_dir / "paired_deltas.csv", "w", newline="", encoding="utf-8") as f:
        fields = ["reading", "left", "right", "metric", "left_mean", "right_mean", "delta_pp"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(summary["paired"])
    (out_dir / "k5_gate.json").write_text(
        json.dumps(summary["k5"], indent=2), encoding="utf-8"
    )
    return out_dir


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run-root", required=True)
    p.add_argument("--out-dir", default=None,
                   help="defaults to <run-root>/analysis")
    args = p.parse_args()
    out = args.out_dir or str(Path(args.run_root) / "analysis")
    summary = aggregate(args.run_root)
    write_outputs(summary, out)
    print(json.dumps({
        "n_runs": summary["n_runs"],
        "n_domains": summary["n_domains"],
        "k5": summary["k5"],
        "arm_macro": summary["arm_macro"],
        "out": str(Path(out).resolve()),
    }, indent=2))


if __name__ == "__main__":
    main()
