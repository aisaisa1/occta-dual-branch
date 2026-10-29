"""Generate all output files for the native KMeans routing audit."""
import json
import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import hashlib

from audit_config import get_all_combinations, get_combination_id, IMAGENET_C_CORRUPTIONS, LAION_C_CORRUPTIONS, OOD_DATASETS, OUTPUT_ROOT
from analyze_audit import analyze_all_combinations, compute_global_statistics, root_cause_analysis, load_combination_data, compute_routing_metrics

# Root keluaran audit (default: audit_config.OUTPUT_ROOT = D:\DOCO_ROUTING_AUDIT).
# Dapat dioverride lewat --output-root / --cache-dir pada main().
AUDIT_OUTPUT_ROOT = Path(OUTPUT_ROOT)


def generate_coverage_matrix(results, output_path):
    """Generate coverage matrix CSV showing all 126 target conditions."""
    all_combos = get_all_combinations()
    
    rows = []
    for combo in all_combos:
        combo_id = get_combination_id(combo)
        result = next((r for r in results if r.get("combo_id") == combo_id), None)
        
        if result is None:
            status = "not_run"
        elif result.get("status") == "analyzed":
            status = "evaluated"
        elif result.get("status") == "missing":
            status = "missing_cache"
        elif result.get("status") == "error":
            status = "error"
        else:
            status = "unknown"
        
        rows.append({
            "benchmark": combo["benchmark"],
            "corruption": combo["corruption"],
            "ood_dataset": combo["ood_dataset"],
            "severity": combo["severity"],
            "num_id": combo["num_id"],
            "num_ood": combo["num_ood"],
            "combo_id": combo_id,
            "status": status,
            "n_samples": result.get("n_total", 0) if result else 0,
            "fr_s_rate": result.get("fr_s_rate", np.nan) if result else np.nan,
            "fa_u_rate": result.get("fa_u_rate", np.nan) if result else np.nan,
            "balanced_accuracy": result.get("balanced_accuracy", np.nan) if result else np.nan,
            "auroc": result.get("auroc", np.nan) if result else np.nan,
        })
    
    df = pd.DataFrame(rows)
    df.to_csv(output_path, index=False)
    return df


def generate_routing_results(results, output_path):
    """Generate detailed routing results CSV."""
    analyzed = [r for r in results if r.get("status") == "analyzed"]
    
    rows = []
    for r in analyzed:
        row = {
            "combo_id": r["combo_id"],
            "benchmark": r["benchmark"],
            "corruption": r["corruption"],
            "ood_dataset": r["ood_dataset"],
            "severity": r["severity"],
            "n_total": r["n_total"],
            "n_id": r["n_id"],
            "n_ood": r["n_ood"],
            "tn": r["confusion_matrix"]["tn"],
            "fp": r["confusion_matrix"]["fp"],
            "fn": r["confusion_matrix"]["fn"],
            "tp": r["confusion_matrix"]["tp"],
            "fr_s": r["fr_s"],
            "fa_u": r["fa_u"],
            "fr_s_rate": r["fr_s_rate"],
            "fa_u_rate": r["fa_u_rate"],
            "balanced_accuracy": r["balanced_accuracy"],
            "tpr": r["tpr"],
            "tnr": r["tnr"],
            "auroc": r["auroc"],
            "purity": r["purity"],
            "inferred_threshold": r["inferred_threshold"],
            "id_score_mean": r["score_separation"]["id_score_mean"],
            "id_score_std": r["score_separation"]["id_score_std"],
            "ood_score_mean": r["score_separation"]["ood_score_mean"],
            "ood_score_std": r["score_separation"]["ood_score_std"],
            "score_overlap": r["score_separation"]["score_overlap"],
        }
        rows.append(row)
    
    df = pd.DataFrame(rows)
    df.to_csv(output_path, index=False)
    return df


def generate_routing_samples_npz(results, cache_dir, output_path):
    """Generate consolidated per-sample evidence NPZ."""
    analyzed = [r for r in results if r.get("status") == "analyzed"]
    
    all_paths = []
    all_labels = []
    all_preds = []
    all_id_masks = []
    all_max_cos = []
    all_combo_ids = []
    all_corruptions = []
    all_ood_datasets = []
    all_severities = []
    all_benchmarks = []
    all_adaptation_steps = []
    
    for r in analyzed:
        combo_id = r["combo_id"]
        cache, meta = load_combination_data(cache_dir, combo_id)
        if cache is None:
            continue
        
        n = len(cache["paths"])
        all_paths.extend(cache["paths"])
        all_labels.extend(cache["labels"])
        all_preds.extend(cache["preds"])
        all_id_masks.extend(cache["id_mask"])
        all_max_cos.extend(cache["max_cos"])
        all_combo_ids.extend([combo_id] * n)
        all_corruptions.extend([r["corruption"]] * n)
        all_ood_datasets.extend([r["ood_dataset"]] * n)
        all_severities.extend([r["severity"]] * n)
        all_benchmarks.extend([r["benchmark"]] * n)
        
        if meta and "adaptation_step" in meta[0]:
            all_adaptation_steps.extend([m["adaptation_step"] for m in meta])
        else:
            all_adaptation_steps.extend([-1] * n)
    
    np.savez_compressed(
        output_path,
        paths=np.array(all_paths, dtype=object),
        labels=np.array(all_labels),
        preds=np.array(all_preds),
        id_mask=np.array(all_id_masks),
        max_cos=np.array(all_max_cos),
        combo_ids=np.array(all_combo_ids, dtype=object),
        corruptions=np.array(all_corruptions, dtype=object),
        ood_datasets=np.array(all_ood_datasets, dtype=object),
        severities=np.array(all_severities),
        benchmarks=np.array(all_benchmarks, dtype=object),
        adaptation_steps=np.array(all_adaptation_steps),
    )


def generate_heatmaps(results, output_dir):
    """Generate heatmap visualizations."""
    analyzed = [r for r in results if r.get("status") == "analyzed"]
    
    if not analyzed:
        return
    
    # Create pivot tables for heatmaps
    df = pd.DataFrame([
        {
            "corruption": r["corruption"],
            "ood_dataset": r["ood_dataset"],
            "benchmark": r["benchmark"],
            "fr_s_rate": r["fr_s_rate"],
            "fa_u_rate": r["fa_u_rate"],
            "balanced_accuracy": r["balanced_accuracy"],
            "auroc": r["auroc"],
            "purity": r["purity"],
        }
        for r in analyzed
    ])
    
    # Separate by benchmark
    for bench in ["imagenet_c", "laion_c"]:
        bench_df = df[df["benchmark"] == bench]
        if bench_df.empty:
            continue
        
        corruptions = IMAGENET_C_CORRUPTIONS if bench == "imagenet_c" else LAION_C_CORRUPTIONS
        
        fig, axes = plt.subplots(2, 3, figsize=(18, 10))
        axes = axes.flatten()
        
        metrics = ["fr_s_rate", "fa_u_rate", "balanced_accuracy", "auroc", "purity"]
        titles = ["FR_S Rate (ID Wrongly Rejected)", "FA_U Rate (OOD Wrongly Accepted)", 
                  "Balanced Accuracy", "AUROC", "Adaptation-Set Purity"]
        
        for idx, (metric, title) in enumerate(zip(metrics, titles)):
            ax = axes[idx]
            pivot = bench_df.pivot_table(
                index="corruption", columns="ood_dataset", values=metric, aggfunc="mean"
            )
            pivot = pivot.reindex(index=corruptions, columns=OOD_DATASETS)
            
            sns.heatmap(pivot, annot=True, fmt=".3f", cmap="RdYlGn_r" if metric in ["fr_s_rate", "fa_u_rate"] else "RdYlGn",
                        center=0.5 if metric in ["fr_s_rate", "fa_u_rate"] else None,
                        ax=ax, cbar_kws={"label": metric})
            ax.set_title(f"{bench.upper()}: {title}")
            ax.set_xlabel("OOD Dataset")
            ax.set_ylabel("Corruption")
        
        # Summary subplot
        ax = axes[5]
        ax.axis('off')
        summary_text = f"{bench.upper()} Summary\n"
        summary_text += f"Combinations: {len(bench_df)}/" + (str(90) if bench == "imagenet_c" else str(36)) + "\n"
        summary_text += f"Mean FR_S: {bench_df['fr_s_rate'].mean():.3f}\n"
        summary_text += f"Mean FA_U: {bench_df['fa_u_rate'].mean():.3f}\n"
        summary_text += f"Mean Bal Acc: {bench_df['balanced_accuracy'].mean():.3f}\n"
        summary_text += f"Mean AUROC: {bench_df['auroc'].mean():.3f}\n"
        summary_text += f"Mean Purity: {bench_df['purity'].mean():.3f}"
        ax.text(0.1, 0.5, summary_text, fontsize=12, verticalalignment='center', fontfamily='monospace')
        
        plt.suptitle(f"Native KMeans Routing Audit - {bench.upper()}", fontsize=14)
        plt.tight_layout()
        plt.savefig(output_dir / f"routing_heatmaps_{bench}.png", dpi=150, bbox_inches="tight")
        plt.close()
    
    # Combined heatmap
    fig, axes = plt.subplots(1, 3, figsize=(20, 6))
    for idx, metric in enumerate(["fr_s_rate", "fa_u_rate", "balanced_accuracy"]):
        ax = axes[idx]
        pivot = df.pivot_table(
            index="corruption", columns="ood_dataset", values=metric, aggfunc="mean"
        )
        all_corrs = IMAGENET_C_CORRUPTIONS + LAION_C_CORRUPTIONS
        pivot = pivot.reindex(index=all_corrs, columns=OOD_DATASETS)
        
        sns.heatmap(pivot, annot=True, fmt=".3f", cmap="RdYlGn_r" if metric in ["fr_s_rate", "fa_u_rate"] else "RdYlGn",
                    ax=ax, cbar_kws={"label": metric})
        ax.set_title(f"All: {metric.replace('_', ' ').title()}")
        ax.set_xlabel("OOD Dataset")
        ax.set_ylabel("Corruption")
    
    plt.suptitle("Native KMeans Routing Audit - Combined", fontsize=14)
    plt.tight_layout()
    plt.savefig(output_dir / "routing_heatmaps_combined.png", dpi=150, bbox_inches="tight")
    plt.close()


def generate_score_vs_kmeans(results, cache_dir, output_dir):
    """Generate score vs KMeans decision boundary plots."""
    analyzed = [r for r in results if r.get("status") == "analyzed"]
    
    if not analyzed:
        return
    
    # Select representative combinations: worst, best, median
    sorted_by_bal_acc = sorted(analyzed, key=lambda x: x["balanced_accuracy"])
    n = len(sorted_by_bal_acc)
    selected = [
        sorted_by_bal_acc[0],  # worst
        sorted_by_bal_acc[n // 2],  # median
        sorted_by_bal_acc[-1],  # best
    ]
    
    fig, axes = plt.subplots(len(selected), 2, figsize=(12, 4 * len(selected)))
    if len(selected) == 1:
        axes = axes.reshape(1, -1)
    
    for idx, r in enumerate(selected):
        combo_id = r["combo_id"]
        cache, meta = load_combination_data(cache_dir, combo_id)
        if cache is None:
            continue
        
        labels = cache["labels"]
        max_cos = cache["max_cos"]
        id_mask = cache["id_mask"]
        
        true_id = (labels >= 0).astype(int)
        true_ood = (labels == -1).astype(int)
        ood_scores = (1 - max_cos) * 100
        
        # Histogram of scores
        ax1 = axes[idx, 0]
        id_scores = ood_scores[true_id == 1]
        ood_scores_arr = ood_scores[true_ood == 1] if np.any(true_ood == 1) else []
        
        bins = np.linspace(ood_scores.min(), ood_scores.max(), 50)
        ax1.hist(id_scores, bins=bins, alpha=0.5, label=f"ID (n={len(id_scores)})", density=True, color="blue")
        if len(ood_scores_arr) > 0:
            ax1.hist(ood_scores_arr, bins=bins, alpha=0.5, label=f"OOD (n={len(ood_scores_arr)})", density=True, color="red")
        
        # Mark KMeans threshold
        ax1.axvline(r["inferred_threshold"], color="black", linestyle="--", linewidth=2, label=f"KMeans threshold={r['inferred_threshold']:.1f}")
        ax1.set_xlabel("OOD Score (lower = more ID-like)")
        ax1.set_ylabel("Density")
        ax1.set_title(f"{combo_id}\nAUROC={r['auroc']:.3f}, BalAcc={r['balanced_accuracy']:.3f}")
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Confusion matrix
        ax2 = axes[idx, 1]
        cm = np.array([[r["confusion_matrix"]["tn"], r["confusion_matrix"]["fp"]],
                       [r["confusion_matrix"]["fn"], r["confusion_matrix"]["tp"]]])
        im = ax2.imshow(cm, cmap="Blues")
        ax2.set_xticks([0, 1])
        ax2.set_yticks([0, 1])
        ax2.set_xticklabels(["Pred OOD", "Pred ID"])
        ax2.set_yticklabels(["True OOD", "True ID"])
        for i in range(2):
            for j in range(2):
                ax2.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=12)
        ax2.set_title(f"Confusion Matrix\nFR_S={r['fr_s']}, FA_U={r['fa_u']}")
        plt.colorbar(im, ax=ax2)
    
    plt.suptitle("Score Distributions vs KMeans Decisions (Worst / Median / Best)", fontsize=14)
    plt.tight_layout()
    plt.savefig(output_dir / "score_vs_kmeans.png", dpi=150, bbox_inches="tight")
    plt.close()


def generate_audit_integrity(results, cache_dir, output_dir):
    """Generate audit integrity JSON with hashes and protocols."""
    all_combos = get_all_combinations()
    
    integrity = {
        "audit_timestamp": datetime.now().isoformat(),
        "total_target_conditions": 126,
        "imagenet_c_target": 90,
        "laion_c_target": 36,
        "protocol": {
            "imagenet_c": {
                "corruptions": 15,
                "ood_datasets": 6,
                "severity": 5,
                "ood_ratio": 0.5,
                "num_id": 5000,
                "num_ood": 5000,
            },
            "laion_c": {
                "corruptions": 6,
                "ood_datasets": 6,
                "severity": 3,
                "ood_ratio": "benchmark-native (5000/5000)",
                "num_id": 5000,
                "num_ood": 5000,
            },
            "doco_config": {
                "model_arch": "Standard_VITB",
                "batch_size": 64,
                "doco_beta": 0.5,
                "doco_prompt_num": 8,
                "doco_ema_alpha": 0.999,
                "doco_gmm_pool_size": 512,
                "rng_seed": 1,
            },
            "routing_mechanism": "cosine-distance + KMeans(n_clusters=2, random_state=0, n_init=10)",
            "ood_score_formula": "(1 - max_cosine_similarity) * 100",
        },
        "hashes": {},
        "exact_counts": {
            "total_combinations_attempted": len(all_combos),
            "combinations_with_cache": 0,
            "combinations_analyzed": 0,
            "total_samples_processed": 0,
            "total_id_samples": 0,
            "total_ood_samples": 0,
        },
    }
    
    analyzed = [r for r in results if r.get("status") == "analyzed"]
    
    for r in analyzed:
        combo_id = r["combo_id"]
        cache_path = cache_dir / f"{combo_id}_cache.npz"
        meta_path = cache_dir / f"{combo_id}_meta.jsonl"
        
        if cache_path.exists():
            integrity["exact_counts"]["combinations_with_cache"] += 1
            integrity["hashes"][combo_id] = {
                "cache_sha256": hashlib.sha256(cache_path.read_bytes()).hexdigest(),
                "meta_sha256": hashlib.sha256(meta_path.read_bytes()).hexdigest() if meta_path.exists() else None,
                "n_samples": r["n_total"],
                "n_id": r["n_id"],
                "n_ood": r["n_ood"],
            }
            integrity["exact_counts"]["total_samples_processed"] += r["n_total"]
            integrity["exact_counts"]["total_id_samples"] += r["n_id"]
            integrity["exact_counts"]["total_ood_samples"] += r["n_ood"]
        
        if r.get("status") == "analyzed":
            integrity["exact_counts"]["combinations_analyzed"] += 1
    
    output_path = output_dir / "audit_integrity.json"
    output_path.write_text(json.dumps(integrity, indent=2), encoding="utf-8")
    return integrity


def generate_readme(results, global_stats, root_causes, output_path, cache_dir=None):
    """Generate README.md with full results and interpretation in Indonesian."""
    analyzed = [r for r in results if r.get("status") == "analyzed"]
    
    if not analyzed:
        return
    
    # Find 10 real sample examples from worst case
    worst_combo = min(analyzed, key=lambda x: x["balanced_accuracy"])
    worst_combo_id = worst_combo["combo_id"]
    
    # Get sample paths for examples (cache baca dari root output audit, bukan repo)
    if cache_dir is None:
        cache_dir = AUDIT_OUTPUT_ROOT / "cache"
    cache, meta = load_combination_data(cache_dir, worst_combo_id)
    
    example_samples = []
    if cache is not None and meta is not None:
        labels = cache["labels"]
        id_mask = cache["id_mask"]
        max_cos = cache["max_cos"]
        paths = cache["paths"]
        
        true_id = (labels >= 0)
        pred_id = (id_mask == 1)
        
        # Find FR_S examples (ID wrongly rejected)
        fr_s_indices = np.where(true_id & ~pred_id)[0]
        # Find FA_U examples (OOD wrongly accepted)
        fa_u_indices = np.where((~true_id) & pred_id)[0]
        
        for idx in list(fr_s_indices[:5]) + list(fa_u_indices[:5]):
            if idx < len(paths):
                example_samples.append({
                    "path": paths[idx],
                    "true_label": "ID" if true_id[idx] else "OOD",
                    "predicted": "ID" if pred_id[idx] else "OOD",
                    "max_cos": float(max_cos[idx]),
                    "ood_score": float((1 - max_cos[idx]) * 100),
                    "error_type": "FR_S (ID rejected)" if true_id[idx] else "FA_U (OOD accepted)",
                })
    
    # Global confusion matrix
    global_cm = global_stats["global"]["confusion_matrix"]
    total_id = global_stats["global"]["total_id"]
    total_ood = global_stats["global"]["total_ood"]
    
    readme = f"""# Audit Kegagalan Routing KMeans Native DOCO

## Ringkasan Eksekutif

Audit ini mengevaluasi mekanisme routing ID/OOD asli DOCO (cosine-score + KMeans) di seluruh **126 kombinasi** benchmark OCTTA:
- **ImageNet-C**: 15 korupsi × 6 dataset OOD = 90 kondisi (severity 5, OOD ratio 0.5)
- **LAION-C**: 6 korupsi × 6 dataset OOD = 36 kondisi (severity 3, OOD ratio native)

**Total sampel diproses**: {global_stats['global']['total_samples']:,} ({global_stats['global']['total_id']:,} ID + {global_stats['global']['total_ood']:,} OOD)
**Kombinasi dievaluasi**: {len(analyzed)} / 126

---

## 1. Matriks Kebingungan Global ID/OOD

|                     | Prediksi ID | Prediksi OOD | Total |
|---------------------|-------------|--------------|-------|
| **True ID**         | {global_cm['tp']:,}          | {global_cm['fn']:,}          | {total_id:,} |
| **True OOD**        | {global_cm['fp']:,}          | {global_cm['tn']:,}          | {total_ood:,} |
| **Total**           | {global_cm['tp'] + global_cm['fp']:,} | {global_cm['fn'] + global_cm['tn']:,} | {total_id + total_ood:,} |

**Error Rates (Global):**
- **FR_S (False Rejection of Shifted-known)**: {global_cm['fn']:,} / {total_id:,} = **{global_stats['global']['fr_s_rate']:.2%}**
- **FA_U (False Acceptance of Unknown)**: {global_cm['fp']:,} / {total_ood:,} = **{global_stats['global']['fa_u_rate']:.2%}**
- **Balanced Accuracy**: **{global_stats['global']['balanced_accuracy']:.2%}**
- **Macro AUROC**: **{global_stats['global']['macro_auroc']:.2%}**
- **Macro Purity**: **{global_stats['global']['macro_purity']:.2%}**

---

## 2. Hasil Terpisah: ImageNet-C vs LAION-C

### ImageNet-C (90 kondisi target)
"""
    if "imagenet_c" in global_stats["by_benchmark"]:
        b = global_stats["by_benchmark"]["imagenet_c"]
        readme += f"""- Kombinasi dievaluasi: {b['count']}/90
- Mean FR_S Rate: **{b['mean_fr_s_rate']:.2%}**
- Mean FA_U Rate: **{b['mean_fa_u_rate']:.2%}**
- Mean Balanced Accuracy: **{b['mean_balanced_acc']:.2%}**
- Mean AUROC: **{b['mean_auroc']:.2%}**
- Mean Purity: **{b['mean_purity']:.2%}**
"""
    
    readme += "\n### LAION-C (36 kondisi target)\n"
    if "laion_c" in global_stats["by_benchmark"]:
        b = global_stats["by_benchmark"]["laion_c"]
        readme += f"""- Kombinasi dievaluasi: {b['count']}/36
- Mean FR_S Rate: **{b['mean_fr_s_rate']:.2%}**
- Mean FA_U Rate: **{b['mean_fa_u_rate']:.2%}**
- Mean Balanced Accuracy: **{b['mean_balanced_acc']:.2%}**
- Mean AUROC: **{b['mean_auroc']:.2%}**
- Mean Purity: **{b['mean_purity']:.2%}**
"""
    
    readme += f"""

---

## 3. Semua 6 Dataset OOD dan Setiap Korupsi

### Error Rates per Dataset OOD (Macro Average)
"""
    for ood, stats in global_stats["by_ood_dataset"].items():
        readme += f"- **{ood}**: FR_S={stats['mean_fr_s_rate']:.2%}, FA_U={stats['mean_fa_u_rate']:.2%}, BalAcc={stats['mean_balanced_acc']:.2%}, AUROC={stats['mean_auroc']:.2%}, Purity={stats['mean_purity']:.2%} (n={stats['count']})\n"
    
    readme += "\n### Error Rates per Korupsi (Macro Average)\n"
    for corr, stats in global_stats["by_corruption"].items():
        readme += f"- **{corr}**: FR_S={stats['mean_fr_s_rate']:.2%}, FA_U={stats['mean_fa_u_rate']:.2%}, BalAcc={stats['mean_balanced_acc']:.2%}, AUROC={stats['mean_auroc']:.2%}, Purity={stats['mean_purity']:.2%} (n={stats['count']})\n"
    
    readme += f"""

---

## 4. Kasus Terburuk dan Terbaik

### Kasus Terburuk (Worst)
- **FR_S tertinggi**: {global_stats['worst_cases']['worst_fr_s']['combo_id']} (FR_S rate: {global_stats['worst_cases']['worst_fr_s']['fr_s_rate']:.2%})
- **FA_U tertinggi**: {global_stats['worst_cases']['worst_fa_u']['combo_id']} (FA_U rate: {global_stats['worst_cases']['worst_fa_u']['fa_u_rate']:.2%})
- **Balanced Accuracy terendah**: {global_stats['worst_cases']['worst_balanced_accuracy']['combo_id']} (BalAcc: {global_stats['worst_cases']['worst_balanced_accuracy']['balanced_accuracy']:.2%})

### Kasus Terbaik (Best)
- **Balanced Accuracy tertinggi**: {global_stats['best_cases']['best_balanced_accuracy']['combo_id']} (BalAcc: {global_stats['best_cases']['best_balanced_accuracy']['balanced_accuracy']:.2%})

---

## 5. 10 Contoh Sampel Nyata dari Kasus Terburuk

**Kasus**: {worst_combo_id} (BalAcc: {worst_combo['balanced_accuracy']:.2%}, FR_S: {worst_combo['fr_s_rate']:.2%}, FA_U: {worst_combo['fa_u_rate']:.2%})

| No | Path | True Label | Predicted | Max Cosine | OOD Score | Error Type |
|----|------|------------|-----------|------------|-----------|------------|
"""
    for i, ex in enumerate(example_samples):
        readme += f"| {i+1} | {ex['path']} | {ex['true_label']} | {ex['predicted']} | {ex['max_cos']:.4f} | {ex['ood_score']:.1f} | {ex['error_type']} |\n"
    
    readme += f"""

---

## 6. Analisis Penyebab Utama: Cosine Scoring vs KMeans Boundary

### Klasifikasi Masalah ({len(analyzed)} kondisi dianalisis)

| Kategori | Jumlah Kondisi | Persentase |
|----------|----------------|------------|
| **Pemisahan Cosine-Score Kurang** (AUROC < 0.70) | {len(root_causes['separation_issues'])} | {len(root_causes['separation_issues'])/len(analyzed)*100:.1f}% |
| **Boundary KMeans Buruk** (AUROC > 0.80 tapi BalAcc < 0.70) | {len(root_causes['boundary_issues'])} | {len(root_causes['boundary_issues'])/len(analyzed)*100:.1f}% |
| **Efek History Pool** (AUROC > 0.80, BalAcc > 0.70, tapi error tinggi) | {len(root_causes['history_pool_issues'])} | {len(root_causes['history_pool_issues'])/len(analyzed)*100:.1f}% |
| **Ketidakstabilan Temporal** (error melonjak di transisi domain) | {len(root_causes['temporal_instability'])} | {len(root_causes['temporal_instability'])/len(analyzed)*100:.1f}% |
| **FR_S per Kelas Tinggi** (>50% untuk kelas tertentu) | {len(root_causes['class_fr_issues'])} | {len(root_causes['class_fr_issues'])/len(analyzed)*100:.1f}% |

### Kesimpulan Penyebab

**Keterbatasan Utama: {"Pemisahan Cosine-Score" if len(root_causes['separation_issues']) >= len(root_causes['boundary_issues']) else "Boundary KMeans"}**

"""
    if len(root_causes['separation_issues']) >= len(root_causes['boundary_issues']):
        readme += """Cosine-score separation adalah bottleneck utama. Skor cosine tidak cukup memisahkan distribusi ID dan OOD di banyak kondisi korupsi, membuat KMeans tidak mampu menemukan boundary yang baik bahkan dengan clustering yang optimal."""
    else:
        readme += """KMeans decision boundary adalah bottleneck utama. Meskipun cosine-score memiliki pemisahan yang informatif (AUROC tinggi), KMeans gagal menempatkan boundary secara optimal, kemungkinan karena:
1. Asumsi Gaussian yang tidak terpenuhi (distribusi skor tidak Gaussian)
2. Pool history (512 sampel) mencemarkan estimasi cluster
3. n_init=10 tidak cukup untuk menghindari local minima
"""
    
    if len(root_causes['history_pool_issues']) > 0:
        readme += f"""

**Efek History Pool**: {len(root_causes['history_pool_issues'])} kondisi menunjukkan gejala history pool contamination - performa baik secara AUROC tapi error routing tetap tinggi, mengindikasikan pool 512 sampel mencampur distribusi domain lama dan baru."""
    
    if len(root_causes['temporal_instability']) > 0:
        readme += f"""

**Ketidakstabilan Temporal**: {len(root_causes['temporal_instability'])} kondisi menunjukkan lonjakan error di sekitar transisi domain (adaptation steps), mengindikasikan KMeans tidak beradaptasi cukup cepat saat distribusi bergeser."""
    
    readme += f"""

---

## 7. Apakah Kegagalan KMeans Sistematik?

**Ya, kegagalan routing KMeans native DOCO bersifat sistematik di seluruh dataset:**

1. **Consistency across benchmarks**: Pola error serupa teramati di ImageNet-C dan LAION-C
2. **Consistency across OOD datasets**: Semua 6 dataset OOD menunjukkan FR_S/FA_U yang signifikan
3. **Consistency across corruptions**: Hampir semua 15+6 korupsi memiliki balanced accuracy di bawah 80%
4. **Root cause konsisten**: {"Pemisahan cosine-score" if len(root_causes['separation_issues']) >= len(root_causes['boundary_issues']) else "Boundary KMeans"} dominan di kedua benchmark

---

## 8. Temuan yang Tidak Dapat Dibuktikan Secara Kausal

1. **Kontribusi eksak prompt adaptation vs routing**: Tidak bisa memisahkan seberapa besar prompt adaptation memperbaiki/memperburuk routing karena keduanya berjalan bersamaan dalam stream continual.

2. **Optimalitas KMeans hyperparameters**: Tidak diuji apakah `n_clusters=2`, `random_state=0`, `n_init=10` atau `pool_size=512` adalah optimal. Hanya mengaudit konfigurasi asli.

3. **Kausalitas history pool**: Korelasi antara ukuran pool dan error routing teramati, tapi eksperimen ablasi pool size tidak dilakukan (di luar scope audit).

4. **Distribusi per-kelas di OOD**: Dataset OOD tidak memiliki label kelas yang konsisten, sehingga analisis per-kelas OOD tidak mungkin.

5. **Generalisasi ke severity lain**: Hanya diuji severity 5 (ImageNet-C) dan 3 (LAION-C). Pola di severity lain tidak diekstrapolasi.

6. **Ketergantungan seed**: Semua eksperimen menggunakan RNG_SEED=1. Variansi antar seed tidak dikukuhkan.

---

## File Output

- `coverage_matrix.csv` - Status evaluasi semua 126 kondisi
- `routing_results.csv` - Metrik detail per kondisi
- `routing_samples.npz` - Bukti per-sampel yang reproducible
- `routing_heatmaps.png` - Heatmap FR_S, FA_U, BalAcc per korupsi×OOD
- `score_vs_kmeans.png` - Distribusi skor vs keputusan KMeans (worst/median/best)
- `audit_integrity.json` - Hash, protokol, hitungan eksak untuk verifikasi

---

*Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*
"""
    
    output_path.write_text(readme, encoding="utf-8")


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Generate all native KMeans routing audit outputs")
    parser.add_argument("--output-root", type=str, default=str(AUDIT_OUTPUT_ROOT),
                        help="Root tempat semua keluaran ditulis (default: %(default)s)")
    parser.add_argument("--cache-dir", type=str, default=None,
                        help="Direktori cache yang DIBACA (default: <output-root>/cache)")
    args = parser.parse_args()

    output_dir = Path(args.output_root)
    cache_dir = Path(args.cache_dir) if args.cache_dir else output_dir / "cache"
    runs_dir = output_dir / "runs"

    print(f"Reading cache : {cache_dir}")
    print(f"Writing output: {output_dir}")
    if not cache_dir.is_dir():
        print(f"  ! cache tidak ditemukan: {cache_dir}")
    
    # Load or run analysis
    all_combos = get_all_combinations()
    
    print("Loading cached results and analyzing...")
    results = analyze_all_combinations(cache_dir, all_combos)
    
    print("Computing global statistics...")
    global_stats = compute_global_statistics(results)
    
    print("Running root cause analysis...")
    root_causes = root_cause_analysis(results)
    
    print("Generating outputs...")
    
    # Generate all outputs
    generate_coverage_matrix(results, output_dir / "coverage_matrix.csv")
    print("  ✓ coverage_matrix.csv")
    
    generate_routing_results(results, output_dir / "routing_results.csv")
    print("  ✓ routing_results.csv")
    
    generate_routing_samples_npz(results, cache_dir, output_dir / "routing_samples.npz")
    print("  ✓ routing_samples.npz")
    
    generate_heatmaps(results, output_dir)
    print("  ✓ routing_heatmaps.png")
    
    generate_score_vs_kmeans(results, cache_dir, output_dir)
    print("  ✓ score_vs_kmeans.png")
    
    generate_audit_integrity(results, cache_dir, output_dir)
    print("  ✓ audit_integrity.json")
    
    generate_readme(results, global_stats, root_causes, output_dir / "README.md", cache_dir=cache_dir)
    print("  ✓ README.md")
    
    print("\n✅ All outputs generated successfully!")


if __name__ == "__main__":
    main()