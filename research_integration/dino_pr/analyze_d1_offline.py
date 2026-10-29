"""CPU-only post-hoc analysis for the completed D1 pilot.

This module reads the immutable D1 run root and writes additional tables/plots.
It never imports the runner, constructs a model, touches CUDA, or changes the
existing D1 result files.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np


ARMS = ("D-NRM", "D-NAT", "D-FRZ", "V-NAT", "V-NRM", "V-FRZ")
STREAMS = ("imagenet_c_places365", "laion_c_places365")
METRICS = ("id_acc", "h_energy", "auroc_route", "fr_s_rate", "fa_u_rate")
PAIRS = (
    ("D-NRM", "V-NAT", "primary_adapted"),
    ("D-NAT", "V-NAT", "dino_preprocess_vs_native_nat"),
    ("D-NRM", "V-NRM", "normalized_adapted"),
    ("D-FRZ", "V-FRZ", "source_only_representation"),
)


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows, fieldnames):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def f(row, key):
    return float(row[key])


def threshold_metrics(labels, id_mask, score, threshold, greater_is_id=True):
    true_id = labels >= 0
    predicted_id = score >= threshold if greater_is_id else score <= threshold
    fr_s = float(np.mean(~predicted_id[true_id])) if np.any(true_id) else float("nan")
    fa_u = float(np.mean(predicted_id[~true_id])) if np.any(~true_id) else float("nan")
    return fr_s, fa_u, float(np.mean(predicted_id == id_mask))


def one_dim_kmeans_boundary(score):
    """Unsupervised two-means boundary; no labels or recorded routing used."""
    values = np.asarray(score, dtype=np.float64)
    lo, hi = float(values.min()), float(values.max())
    centers = np.array([lo, hi], dtype=np.float64)
    for _ in range(100):
        distances = np.abs(values[:, None] - centers[None, :])
        groups = np.argmin(distances, axis=1)
        new_centers = np.array([
            values[groups == i].mean() if np.any(groups == i) else centers[i]
            for i in range(2)
        ])
        if np.allclose(new_centers, centers, rtol=0, atol=1e-12):
            break
        centers = new_centers
    boundary = float(np.mean(np.sort(centers)))
    return boundary, tuple(float(x) for x in np.sort(centers))


def oracle_boundary(labels, score, greater_is_id=True):
    """Best threshold by labels, explicitly diagnostic and non-deployable."""
    order = np.argsort(score)
    values = np.asarray(score)[order]
    candidates = np.unique(values)
    if len(candidates) > 2000:
        candidates = np.quantile(values, np.linspace(0, 1, 2001))
    best = None
    for threshold in candidates:
        predicted = score >= threshold if greater_is_id else score <= threshold
        true_id = labels >= 0
        fr_s = np.mean(~predicted[true_id])
        fa_u = np.mean(predicted[~true_id])
        balanced = 1.0 - 0.5 * (fr_s + fa_u)
        candidate = (float(balanced), float(threshold), float(fr_s), float(fa_u))
        if best is None or candidate[0] > best[0]:
            best = candidate
    return {"balanced_accuracy": best[0], "threshold": best[1],
            "fr_s": best[2], "fa_u": best[3]}


def threshold_for_fa(labels, score, target_fa, greater_is_id=True):
    """Closest diagnostic threshold at the recorded FA_U target."""
    true_id = labels >= 0
    ood = ~true_id
    candidates = np.unique(score)
    best = None
    for threshold in candidates:
        predicted = score >= threshold if greater_is_id else score <= threshold
        fa_u = float(np.mean(predicted[ood]))
        distance = abs(fa_u - target_fa)
        fr_s = float(np.mean(~predicted[true_id]))
        item = (distance, fr_s, float(fa_u), float(threshold))
        if best is None or item < best:
            best = item
    return {"threshold": best[3], "fr_s": best[1], "fa_u": best[2],
            "target_fa_u": float(target_fa)}


def analyze_boundaries(run_root, output):
    rows = []
    for arm in ARMS:
        for stream in STREAMS:
            cache_dir = run_root / arm / stream / "cache"
            for cache_path in sorted(cache_dir.glob("*_cache.npz")):
                z = np.load(cache_path, allow_pickle=True)
                labels = z["labels"]
                id_mask = z["id_mask"].astype(bool)
                score = z["max_cos"].astype(np.float64)
                boundary, centers = one_dim_kmeans_boundary(score)
                # Higher max cosine is treated as ID for this diagnostic.
                km_fr, km_fa, agreement = threshold_metrics(
                    labels, id_mask, score, boundary, True)
                oracle = oracle_boundary(labels, score, True)
                recorded_fa = float(np.mean(id_mask[labels < 0]))
                matched = threshold_for_fa(labels, score, recorded_fa, True)
                domain = cache_path.name.replace("_cache.npz", "")
                rows.append({
                    "arm": arm, "stream": stream, "domain": domain,
                    "kmeans_boundary": boundary,
                    "kmeans_center_low": centers[0],
                    "kmeans_center_high": centers[1],
                    "kmeans_fr_s": km_fr, "kmeans_fa_u": km_fa,
                    "kmeans_route_agreement": agreement,
                    "recorded_fa_u": recorded_fa,
                    "matched_fa_u_threshold": matched["threshold"],
                    "matched_fa_u_fr_s": matched["fr_s"],
                    "matched_fa_u_actual": matched["fa_u"],
                    "oracle_threshold": oracle["threshold"],
                    "oracle_fr_s": oracle["fr_s"],
                    "oracle_fa_u": oracle["fa_u"],
                    "oracle_balanced_accuracy": oracle["balanced_accuracy"],
                    "n_id": int(np.sum(labels >= 0)),
                    "n_ood": int(np.sum(labels < 0)),
                })
    fields = list(rows[0])
    write_csv(output / "boundary_diagnostics.csv", rows, fields)
    return rows


def make_plots(domain_rows, boundary_rows, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for stream, title in ((STREAMS[0], "ImageNet-C"), (STREAMS[1], "LAION-C")):
        subset = [r for r in domain_rows if r["stream"] == stream]
        fig, axes = plt.subplots(5, 1, figsize=(14, 15), sharex=True)
        x = sorted({int(r["corruption_index"]) for r in subset})
        for ax, metric in zip(axes, METRICS):
            for arm in ARMS:
                seq = sorted((r for r in subset if r["arm"] == arm),
                             key=lambda r: int(r["corruption_index"]))
                ax.plot([int(r["corruption_index"]) for r in seq],
                        [f(r, metric) for r in seq], marker="o", label=arm)
            ax.set_ylabel(metric)
            ax.grid(alpha=0.25)
        axes[0].legend(ncol=3, fontsize=8)
        axes[-1].set_xlabel("continual corruption index (original order)")
        fig.suptitle("D1 continual trajectory: " + title)
        fig.tight_layout()
        fig.savefig(output / ("trajectory_" + stream + ".png"), dpi=160)
        plt.close(fig)

    # Primary paired D-NRM vs V-NAT domain deltas.
    for stream, title in ((STREAMS[0], "ImageNet-C"), (STREAMS[1], "LAION-C")):
        subset = [r for r in domain_rows if r["stream"] == stream]
        fig, axes = plt.subplots(len(METRICS), 1, figsize=(14, 13), sharex=True)
        for ax, metric in zip(axes, METRICS):
            left = {(r["corruption_index"], r["corruption"]): f(r, metric)
                    for r in subset if r["arm"] == "D-NRM"}
            right = {(r["corruption_index"], r["corruption"]): f(r, metric)
                     for r in subset if r["arm"] == "V-NAT"}
            keys = sorted(left)
            ax.axhline(0, color="black", linewidth=0.7)
            ax.bar(range(len(keys)), [left[k] - right[k] for k in keys])
            ax.set_ylabel(metric + "\nD−V")
            ax.grid(alpha=0.2, axis="y")
        axes[-1].set_xticks(range(len(keys)))
        axes[-1].set_xticklabels([k[1] for k in keys], rotation=45, ha="right")
        fig.suptitle("Primary paired domain delta: D-NRM − V-NAT (" + title + ")")
        fig.tight_layout()
        fig.savefig(output / ("paired_delta_" + stream + ".png"), dpi=160)
        plt.close(fig)

    # Boundary diagnostic: recorded versus unsupervised KMeans FR_S.
    fig, ax = plt.subplots(figsize=(10, 6))
    for arm in ARMS:
        vals = [r for r in boundary_rows if r["arm"] == arm]
        ax.scatter([r["recorded_fa_u"] for r in vals],
                   [r["kmeans_fr_s"] for r in vals], label=arm, alpha=0.75)
    ax.set_xlabel("recorded FA_U (diagnostic reference)")
    ax.set_ylabel("unsupervised KMeans-boundary FR_S")
    ax.set_title("Score boundary diagnostic; labels not used by KMeans")
    ax.grid(alpha=0.25)
    ax.legend(ncol=3)
    fig.tight_layout()
    fig.savefig(output / "boundary_fr_s_vs_fa_u.png", dpi=160)
    plt.close(fig)


def write_domain_markdown(output, domain_rows):
    lines = ["# D1 Domain Metrics in Original Continual Order", ""]
    for stream, title in ((STREAMS[0], "ImageNet-C (D0-D14)"),
                          (STREAMS[1], "LAION-C (D0-D5)")):
        lines += ["## " + title, ""]
        subset = sorted((r for r in domain_rows if r["stream"] == stream),
                        key=lambda r: (int(r["corruption_index"]), r["arm"]))
        for metric, label in (("id_acc", "ACC"), ("h_energy", "H-energy"),
                              ("auroc_route", "AUROC_route"),
                              ("fr_s_rate", "FR_S"), ("fa_u_rate", "FA_U")):
            lines += ["### " + label, "",
                      "| index | corruption | " + " | ".join(ARMS) + " |",
                      "|---:|---|" + "---:|" * len(ARMS)]
            by_key = {}
            for row in subset:
                by_key.setdefault((row["corruption_index"], row["corruption"]), {})[
                    row["arm"]] = f(row, metric)
            for (idx, corruption), values in by_key.items():
                lines.append("| {} | {} | {} |".format(
                    idx, corruption,
                    " | ".join("{:.4f}".format(values[a]) for a in ARMS)))
            lines.append("")
    (output / "domain_metrics_original_order.md").write_text(
        "\n".join(lines), encoding="utf-8")


def write_report(output, domain_rows, boundary_rows, relationship_summary):
    # Summaries are generated here rather than hand-entered, so the report stays
    # tied to the immutable CSV/cache inputs.
    by_arm = {}
    for arm in ARMS:
        vals = [r for r in domain_rows if r["arm"] == arm]
        by_arm[arm] = {
            metric: float(np.mean([f(r, metric) for r in vals]))
            for metric in METRICS
        }
    boundary = {}
    for arm in ARMS:
        vals = [r for r in boundary_rows if r["arm"] == arm]
        boundary[arm] = {
            key: float(np.mean([float(r[key]) for r in vals]))
            for key in ("kmeans_fr_s", "kmeans_fa_u", "recorded_fa_u",
                        "matched_fa_u_fr_s", "oracle_fr_s", "oracle_fa_u",
                        "kmeans_route_agreement")
        }
    report = output / "D1_OFFLINE_ANALYSIS.md"
    lines = [
        "# D1 Offline Continual Analysis",
        "",
        "CPU-only post-hoc analysis of `D:\\DOCO_D1_PILOT` and the D1 result CSV.",
        "No GPU, model, runner, baseline file, or original result was changed.",
        "All plots and complete domain tables are in this directory.",
        "",
        "## Scope and ordering",
        "",
        "`trajectory_*.png`, `domain_metrics_original_order.csv`, and "
        "`domain_metrics_original_order.md` retain the recorded continual order: ImageNet-C "
        "D0–D14 and LAION-C D0–D5. Metrics are ACC, energy H-score, routing AUROC, FR_S, "
        "and FA_U for all six arms.",
        "",
        "## Paired domain analysis",
        "",
        "`paired_domain_metrics.csv` contains every same-domain delta for the four declared "
        "comparisons: D-NRM−V-NAT, D-NAT−V-NAT, D-NRM−V-NRM, and D-FRZ−V-FRZ.",
        "The primary D-NRM−V-NAT plots are `paired_delta_*.png`.",
        "",
        "## Adaptation versus corruption difficulty",
        "",
        "`adaptation_effects.csv` compares adapted−frozen at the same stream/domain index: "
        "D-NRM−D-FRZ and V-NAT−V-FRZ. Frozen trajectories are retained as a difficulty "
        "control; a common early/late pattern in frozen and adapted arms cannot be attributed "
        "to adaptation alone.",
        "",
        "## Boundary diagnostics",
        "",
        "`boundary_diagnostics.csv` contains three distinct quantities:",
        "",
        "- `kmeans_*`: a one-dimensional, label-free two-means boundary on cached `max_cos`; labels are not used to form it.",
        "- `oracle_*`: label-informed threshold selected for balanced accuracy; diagnostic only and not deployable.",
        "- `matched_fa_u_*`: label-informed threshold chosen to match recorded FA_U; diagnostic only, not a proposed deployment rule.",
        "",
        "The unsupervised boundary is compared with recorded routing in `boundary_fr_s_vs_fa_u.png`.",
        "",
        "## Arm-level boundary summary",
        "",
        "| arm | KMeans FR_S | KMeans FA_U | recorded FA_U | matched-FA_U FR_S | oracle FR_S | oracle FA_U | route agreement |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in ARMS:
        b = boundary[arm]
        lines.append("| {} | {:.4f} | {:.4f} | {:.4f} | {:.4f} | {:.4f} | {:.4f} | {:.4f} |".format(
            arm, b["kmeans_fr_s"], b["kmeans_fa_u"], b["recorded_fa_u"],
            b["matched_fa_u_fr_s"], b["oracle_fr_s"], b["oracle_fa_u"],
            b["kmeans_route_agreement"]))
    lines += [
        "",
        "## Domain causes and admissions",
        "",
        "`domain_admission_relationships.csv` joins each row to cached admitted sample count/rate "
        "and per-batch admission range. `domain_drop_ranking.csv` ranks primary D-NRM versus "
        "V-NAT ACC gaps. These are descriptive associations, not causal effects.",
        "",
        "| arm | predictor | Pearson with ACC | Spearman with ACC | n domains |",
        "|---|---|---:|---:|---:|",
    ]
    for arm in ("D-NRM", "V-NAT"):
        summary = relationship_summary[arm]
        for predictor in ("fr_s_rate", "purity", "admitted_rate", "adaptation_acc_gain"):
            lines.append("| {} | {} | {:.3f} | {:.3f} | {} |".format(
                arm, predictor,
                summary[predictor + "_vs_acc_pearson"],
                summary[predictor + "_vs_acc_spearman"], summary["n_domains"]))
    lines += [
        "",
        "High FR_S and low purity co-occur with low ACC, while admission rate is positively "
        "associated with ACC. Corruption severity/order and routing state are confounded here; "
        "these correlations do not establish that routing caused the ACC changes.",
        "",
        "## Priority hypotheses (not causal conclusions)",
        "",
        "1. **Representation-corruption interaction:** DINO's lower ACC on the early severe "
        "ImageNet-C noise block, while frozen DINO is competitive late, suggests a "
        "corruption-specific representation/head interaction. Test with matched clean/noise "
        "severity and per-class confusion analysis; current data do not establish causality.",
        "2. **Routing-admission tradeoff:** DINO's lower FA_U and higher routing AUROC may alter "
        "which samples enter adaptation, explaining the different adapted−frozen response. "
        "Test by replaying identical cached batches under a fixed admission mask; do not infer "
        "causality from the observed correlations.",
        "3. **One-dimensional boundary insufficiency:** label-free KMeans on `max_cos` may not "
        "reproduce the native multi-feature routing boundary, especially where matched-FA_U "
        "FR_S differs. Test multivariate cached-feature boundaries offline before proposing "
        "any deployable threshold change.",
        "",
        "STOP: this is post-hoc D1 analysis only. No D2 run was started.",
    ]
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")


def rankdata(values):
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=np.float64)
    ranks[order] = np.arange(len(values), dtype=np.float64)
    return ranks


def corr(x, y):
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    if len(x) < 2 or np.std(x) == 0 or np.std(y) == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def add_admission_analysis(run_root, output, domain_rows, adaptation_rows):
    """Join cached admissions and same-domain adapted-minus-frozen effects."""
    gain_index = {
        (r["stream"], r["corruption_index"], r["corruption"], r["comparison"]): r
        for r in adaptation_rows
    }
    rows = []
    for base in domain_rows:
        cache_dir = run_root / base["arm"] / base["stream"] / "cache"
        prefix = "{}_{}_{}_sev".format(
            base["stream"].replace("_places365", ""), base["corruption"],
            "5" if base["stream"].startswith("imagenet") else "3")
        candidates = list(cache_dir.glob(prefix + "_cache.npz"))
        if len(candidates) != 1:
            # Fall back to the unique corruption match to avoid assumptions about
            # domain-id spelling while keeping the join deterministic.
            candidates = list(cache_dir.glob("*_%s_*_cache.npz" % base["corruption"]))
        if len(candidates) != 1:
            raise RuntimeError("cache join failed for %s" % base)
        z = np.load(candidates[0], allow_pickle=True)
        mask = z["id_mask"].astype(bool)
        batch = z["batch_idx"]
        per_batch = np.bincount(batch, weights=mask.astype(np.float64))
        row = dict(base)
        row.update({
            "admitted_n": int(mask.sum()),
            "admitted_rate": float(mask.mean()),
            "mean_admitted_per_batch": float(per_batch.mean()),
            "min_admitted_per_batch": float(per_batch.min()),
            "max_admitted_per_batch": float(per_batch.max()),
        })
        if base["arm"] == "D-NRM":
            gain = gain_index[(base["stream"], base["corruption_index"],
                               base["corruption"], "DINO_adaptation")]
            row["adaptation_acc_gain"] = float(gain["id_acc_gain"])
            row["adaptation_h_gain"] = float(gain["h_energy_gain"])
        elif base["arm"] == "V-NAT":
            gain = gain_index[(base["stream"], base["corruption_index"],
                               base["corruption"], "ViT_adaptation")]
            row["adaptation_acc_gain"] = float(gain["id_acc_gain"])
            row["adaptation_h_gain"] = float(gain["h_energy_gain"])
        else:
            row["adaptation_acc_gain"] = float("nan")
            row["adaptation_h_gain"] = float("nan")
        rows.append(row)
    write_csv(output / "domain_admission_relationships.csv", rows, list(rows[0]))

    # Primary same-domain diagnostic relationships. These are descriptive only.
    summaries = {}
    for arm in ("D-NRM", "V-NAT"):
        values = [r for r in rows if r["arm"] == arm]
        summaries[arm] = {}
        for predictor in ("fr_s_rate", "purity", "admitted_rate", "adaptation_acc_gain",
                          "adaptation_h_gain"):
            valid = [r for r in values if not math.isnan(float(r[predictor]))]
            summaries[arm][predictor + "_vs_acc_pearson"] = corr(
                [f(r, predictor) for r in valid], [f(r, "id_acc") for r in valid])
            summaries[arm][predictor + "_vs_acc_spearman"] = corr(
                rankdata([f(r, predictor) for r in valid]),
                rankdata([f(r, "id_acc") for r in valid]))
        summaries[arm]["n_domains"] = len(values)
    (output / "relationship_summary.json").write_text(
        json.dumps(summaries, indent=2), encoding="utf-8")
    return rows, summaries


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    args = parser.parse_args()
    output = args.results / "offline_analysis"
    output.mkdir(parents=True, exist_ok=True)
    domain_rows = read_csv(args.results / "per_domain.csv")
    domain_fields = list(domain_rows[0])
    write_csv(output / "domain_metrics_original_order.csv", domain_rows, domain_fields)

    paired_rows = []
    index = {(r["stream"], r["corruption_index"], r["corruption"], r["arm"]): r
             for r in domain_rows}
    for left, right, comparison in PAIRS:
        for stream in STREAMS:
            keys = sorted((r["corruption_index"], r["corruption"])
                          for r in domain_rows if r["stream"] == stream and r["arm"] == left)
            for idx, corruption in keys:
                l = index[(stream, idx, corruption, left)]
                r = index[(stream, idx, corruption, right)]
                row = {"comparison": comparison, "left_arm": left, "right_arm": right,
                       "stream": stream, "corruption_index": idx, "corruption": corruption}
                for metric in METRICS:
                    row[metric + "_left"] = f(l, metric)
                    row[metric + "_right"] = f(r, metric)
                    row[metric + "_delta"] = f(l, metric) - f(r, metric)
                paired_rows.append(row)
    write_csv(output / "paired_domain_metrics.csv", paired_rows, list(paired_rows[0]))

    adaptation_rows = []
    for adapted, frozen, comparison in (("D-NRM", "D-FRZ", "DINO_adaptation"),
                                         ("V-NAT", "V-FRZ", "ViT_adaptation")):
        for stream in STREAMS:
            keys = sorted((r["corruption_index"], r["corruption"])
                          for r in domain_rows if r["stream"] == stream and r["arm"] == adapted)
            for idx, corruption in keys:
                a = index[(stream, idx, corruption, adapted)]
                z = index[(stream, idx, corruption, frozen)]
                row = {"comparison": comparison, "adapted_arm": adapted, "frozen_arm": frozen,
                       "stream": stream, "corruption_index": idx, "corruption": corruption}
                for metric in METRICS:
                    row[metric + "_adapted"] = f(a, metric)
                    row[metric + "_frozen"] = f(z, metric)
                    row[metric + "_gain"] = f(a, metric) - f(z, metric)
                adaptation_rows.append(row)
    write_csv(output / "adaptation_effects.csv", adaptation_rows, list(adaptation_rows[0]))
    write_domain_markdown(output, domain_rows)

    boundary_rows = analyze_boundaries(args.run_root, output)
    admission_rows, relationship_summary = add_admission_analysis(
        args.run_root, output, domain_rows, adaptation_rows)
    primary = [r for r in admission_rows if r["arm"] == "D-NRM"]
    native = {(r["stream"], r["corruption_index"], r["corruption"]): r
              for r in admission_rows if r["arm"] == "V-NAT"}
    drops = []
    for row in primary:
        key = (row["stream"], row["corruption_index"], row["corruption"])
        right = native[key]
        drops.append({
            "stream": row["stream"], "corruption_index": row["corruption_index"],
            "corruption": row["corruption"], "dino_acc": row["id_acc"],
            "vit_acc": right["id_acc"],
            "dino_minus_vit_acc": f(row, "id_acc") - f(right, "id_acc"),
            "dino_fr_s": row["fr_s_rate"], "dino_purity": row["purity"],
            "dino_admitted_n": row["admitted_n"],
            "dino_admitted_rate": row["admitted_rate"],
            "dino_adaptation_acc_gain": row["adaptation_acc_gain"],
        })
    drops.sort(key=lambda r: float(r["dino_minus_vit_acc"]))
    write_csv(output / "domain_drop_ranking.csv", drops, list(drops[0]))
    make_plots(domain_rows, boundary_rows, output)
    write_report(output, domain_rows, boundary_rows, relationship_summary)
    print(json.dumps({"output": str(output), "domains": len(domain_rows),
                      "paired_rows": len(paired_rows), "boundary_rows": len(boundary_rows)},
                     indent=2))


if __name__ == "__main__":
    main()
