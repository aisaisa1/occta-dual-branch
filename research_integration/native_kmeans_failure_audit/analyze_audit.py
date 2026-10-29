"""Analysis module for computing routing error metrics from cached results."""
import json
import numpy as np
from pathlib import Path
from sklearn.metrics import roc_auc_score, confusion_matrix
from scipy.stats import entropy


def load_combination_data(cache_dir, combo_id):
    """Load cached data for a single combination."""
    cache_path = cache_dir / f"{combo_id}_cache.npz"
    meta_path = cache_dir / f"{combo_id}_meta.jsonl"
    
    if not cache_path.exists() or not meta_path.exists():
        return None, None
    
    cache = np.load(cache_path, allow_pickle=True)
    meta = []
    with open(meta_path, "r") as f:
        for line in f:
            meta.append(json.loads(line))
    
    return cache, meta


def compute_routing_metrics(cache, meta, combo):
    """Compute all routing error metrics for a combination."""
    # True labels: 1 for ID (label >= 0), 0 for OOD (label == -1)
    labels = cache["labels"]
    true_id = (labels >= 0).astype(int)
    true_ood = (labels == -1).astype(int)
    
    # Native KMeans predictions (id_mask: 1=ID, 0=OOD)
    id_mask = cache["id_mask"]
    pred_id = id_mask.astype(int)
    pred_ood = 1 - id_mask
    
    # Cosine scores (higher = more ID-like)
    max_cos = cache["max_cos"]
    ood_scores = (1 - max_cos) * 100  # DOCO's internal OOD score
    
    # Basic counts
    n_id = true_id.sum()
    n_ood = true_ood.sum()
    n_total = len(labels)
    
    # Confusion matrix
    # True ID: 1, True OOD: 0
    # Pred ID: 1, Pred OOD: 0
    cm = confusion_matrix(true_id, pred_id, labels=[0, 1])
    # cm[0,0] = TN (OOD correctly rejected)
    # cm[0,1] = FP (OOD wrongly accepted) = FA_U
    # cm[1,0] = FN (ID wrongly rejected) = FR_S
    # cm[1,1] = TP (ID correctly accepted)
    
    tn, fp, fn, tp = cm[0,0], cm[0,1], cm[1,0], cm[1,1]
    
    # Error metrics
    fr_s = fn  # False Rejection of Shifted-known (ID wrongly rejected)
    fa_u = fp  # False Acceptance of Unknown (OOD wrongly accepted)
    
    fr_s_rate = fn / n_id if n_id > 0 else 0.0
    fa_u_rate = fp / n_ood if n_ood > 0 else 0.0
    
    # Routing balanced accuracy
    tpr = tp / n_id if n_id > 0 else 0.0  # True Positive Rate (ID recall)
    tnr = tn / n_ood if n_ood > 0 else 0.0  # True Negative Rate (OOD recall)
    balanced_acc = (tpr + tnr) / 2
    
    # Cosine-score AUROC (using ood_scores: lower = more ID-like, so invert)
    # AUROC with score where higher = more ID-like
    id_scores = -ood_scores  # higher = more ID-like
    try:
        auroc = roc_auc_score(true_id, id_scores)
    except ValueError:
        auroc = 0.5
    
    # Adaptation-set purity: fraction of accepted samples that are truly ID
    n_accepted = pred_id.sum()
    purity = tp / n_accepted if n_accepted > 0 else 0.0
    
    # Per-known-class false rejection (where labels exist)
    per_class_fr = {}
    if n_id > 0:
        id_indices = np.where(true_id == 1)[0]
        id_labels = labels[id_indices]
        id_preds = pred_id[id_indices]
        unique_classes = np.unique(id_labels)
        for cls in unique_classes:
            cls_mask = (id_labels == cls)
            cls_total = cls_mask.sum()
            cls_rejected = (id_preds[cls_mask] == 0).sum()
            per_class_fr[int(cls)] = {
                "total": int(cls_total),
                "rejected": int(cls_rejected),
                "fr_rate": float(cls_rejected / cls_total) if cls_total > 0 else 0.0,
            }
    
    # Temporal errors around domain switches (adaptation steps)
    # Track when id_mask distribution changes significantly
    if "adaptation_step" in meta[0]:
        steps = np.array([m["adaptation_step"] for m in meta])
        unique_steps = np.unique(steps)
        step_errors = {}
        for step in unique_steps:
            step_mask = (steps == step)
            step_true_id = true_id[step_mask]
            step_pred_id = pred_id[step_mask]
            if len(step_true_id) > 0:
                step_cm = confusion_matrix(step_true_id, step_pred_id, labels=[0, 1])
                if step_cm.shape == (2, 2):
                    step_tn, step_fp, step_fn, step_tp = step_cm[0,0], step_cm[0,1], step_cm[1,0], step_cm[1,1]
                    step_n_id = step_true_id.sum()
                    step_n_ood = (1 - step_true_id).sum()
                    step_errors[int(step)] = {
                        "n_samples": int(len(step_true_id)),
                        "n_id": int(step_n_id),
                        "n_ood": int(step_n_ood),
                        "fr_s": int(step_fn),
                        "fa_u": int(step_fp),
                        "fr_s_rate": float(step_fn / step_n_id) if step_n_id > 0 else 0.0,
                        "fa_u_rate": float(step_fp / step_n_ood) if step_n_ood > 0 else 0.0,
                    }
    else:
        step_errors = {}
    
    # KMeans centers and history
    # The KMeans is fit on pooled scores (history pool + current batch)
    # We can't recover exact centers from cache without re-running, but we can compute
    # the effective threshold used
    if len(ood_scores) > 0:
        # The KMeans decision boundary is approximately at the midpoint of the two centers
        # Since we have the predictions, we can infer the threshold
        id_scores = ood_scores[pred_id == 1]
        ood_scores_accepted = ood_scores[pred_id == 0]
        if len(id_scores) > 0 and len(ood_scores_accepted) > 0:
            inferred_threshold = (id_scores.max() + ood_scores_accepted.min()) / 2
        else:
            inferred_threshold = np.median(ood_scores)
    else:
        inferred_threshold = 0.0
    
    # Score separation metrics
    id_ood_scores = ood_scores[true_id == 1]
    ood_ood_scores = ood_scores[true_ood == 1]
    
    score_separation = {
        "id_score_mean": float(np.mean(id_ood_scores)) if len(id_ood_scores) > 0 else 0.0,
        "id_score_std": float(np.std(id_ood_scores)) if len(id_ood_scores) > 0 else 0.0,
        "ood_score_mean": float(np.mean(ood_ood_scores)) if len(ood_ood_scores) > 0 else 0.0,
        "ood_score_std": float(np.std(ood_ood_scores)) if len(ood_ood_scores) > 0 else 0.0,
        "score_overlap": float(np.sum((id_ood_scores[:, None] > ood_ood_scores[None, :]).astype(float)) / (len(id_ood_scores) * len(ood_ood_scores))) if len(id_ood_scores) > 0 and len(ood_ood_scores) > 0 else 0.0,
    }
    
    return {
        "combo_id": combo["combo_id"] if "combo_id" in combo else get_combination_id(combo),
        "benchmark": combo["benchmark"],
        "corruption": combo["corruption"],
        "ood_dataset": combo["ood_dataset"],
        "severity": combo["severity"],
        "n_total": int(n_total),
        "n_id": int(n_id),
        "n_ood": int(n_ood),
        "confusion_matrix": {
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)
        },
        "fr_s": int(fr_s),
        "fa_u": int(fa_u),
        "fr_s_rate": float(fr_s_rate),
        "fa_u_rate": float(fa_u_rate),
        "balanced_accuracy": float(balanced_acc),
        "tpr": float(tpr),
        "tnr": float(tnr),
        "auroc": float(auroc),
        "purity": float(purity),
        "inferred_threshold": float(inferred_threshold),
        "score_separation": score_separation,
        "per_class_fr": per_class_fr,
        "step_errors": step_errors,
    }


def get_combination_id(combo):
    return f"{combo['benchmark']}_{combo['corruption']}_{combo['ood_dataset']}_sev{combo['severity']}"


def analyze_all_combinations(cache_dir, combos):
    """Analyze all combinations and return aggregated results."""
    results = []
    for combo in combos:
        combo_id = get_combination_id(combo)
        cache, meta = load_combination_data(cache_dir, combo_id)
        if cache is None:
            results.append({
                "combo_id": combo_id,
                "status": "missing",
                "benchmark": combo["benchmark"],
                "corruption": combo["corruption"],
                "ood_dataset": combo["ood_dataset"],
            })
            continue
        
        try:
            metrics = compute_routing_metrics(cache, meta, combo)
            metrics["status"] = "analyzed"
            results.append(metrics)
        except Exception as e:
            results.append({
                "combo_id": combo_id,
                "status": "error",
                "error": str(e),
                "benchmark": combo["benchmark"],
                "corruption": combo["corruption"],
                "ood_dataset": combo["ood_dataset"],
            })
    
    return results


def compute_global_statistics(results):
    """Compute global statistics across all combinations."""
    analyzed = [r for r in results if r.get("status") == "analyzed"]
    
    if not analyzed:
        return {}
    
    # Global confusion matrix
    global_cm = {"tn": 0, "fp": 0, "fn": 0, "tp": 0}
    for r in analyzed:
        for k in global_cm:
            global_cm[k] += r["confusion_matrix"][k]
    
    global_n_id = global_cm["tp"] + global_cm["fn"]
    global_n_ood = global_cm["tn"] + global_cm["fp"]
    
    global_fr_s = global_cm["fn"]
    global_fa_u = global_cm["fp"]
    global_fr_s_rate = global_fr_s / global_n_id if global_n_id > 0 else 0.0
    global_fa_u_rate = global_fa_u / global_n_ood if global_n_ood > 0 else 0.0
    global_balanced_acc = ((global_cm["tp"] / global_n_id) + (global_cm["tn"] / global_n_ood)) / 2 if global_n_id > 0 and global_n_ood > 0 else 0.0
    
    # Macro averages
    macro_fr_s_rate = np.mean([r["fr_s_rate"] for r in analyzed])
    macro_fa_u_rate = np.mean([r["fa_u_rate"] for r in analyzed])
    macro_balanced_acc = np.mean([r["balanced_accuracy"] for r in analyzed])
    macro_auroc = np.mean([r["auroc"] for r in analyzed])
    macro_purity = np.mean([r["purity"] for r in analyzed])
    
    # Worst and best cases
    worst_fr_s = max(analyzed, key=lambda x: x["fr_s_rate"])
    worst_fa_u = max(analyzed, key=lambda x: x["fa_u_rate"])
    worst_balanced = min(analyzed, key=lambda x: x["balanced_accuracy"])
    best_balanced = max(analyzed, key=lambda x: x["balanced_accuracy"])
    
    # By benchmark
    by_benchmark = {}
    for bench in ["imagenet_c", "laion_c"]:
        bench_results = [r for r in analyzed if r["benchmark"] == bench]
        if bench_results:
            by_benchmark[bench] = {
                "count": len(bench_results),
                "mean_fr_s_rate": float(np.mean([r["fr_s_rate"] for r in bench_results])),
                "mean_fa_u_rate": float(np.mean([r["fa_u_rate"] for r in bench_results])),
                "mean_balanced_acc": float(np.mean([r["balanced_accuracy"] for r in bench_results])),
                "mean_auroc": float(np.mean([r["auroc"] for r in bench_results])),
                "mean_purity": float(np.mean([r["purity"] for r in bench_results])),
            }
    
    # By corruption
    by_corruption = {}
    corruptions = set(r["corruption"] for r in analyzed)
    for corr in sorted(corruptions):
        corr_results = [r for r in analyzed if r["corruption"] == corr]
        by_corruption[corr] = {
            "count": len(corr_results),
            "mean_fr_s_rate": float(np.mean([r["fr_s_rate"] for r in corr_results])),
            "mean_fa_u_rate": float(np.mean([r["fa_u_rate"] for r in corr_results])),
            "mean_balanced_acc": float(np.mean([r["balanced_accuracy"] for r in corr_results])),
            "mean_auroc": float(np.mean([r["auroc"] for r in corr_results])),
            "mean_purity": float(np.mean([r["purity"] for r in corr_results])),
        }
    
    # By OOD dataset
    by_ood = {}
    ood_datasets = set(r["ood_dataset"] for r in analyzed)
    for ood in sorted(ood_datasets):
        ood_results = [r for r in analyzed if r["ood_dataset"] == ood]
        by_ood[ood] = {
            "count": len(ood_results),
            "mean_fr_s_rate": float(np.mean([r["fr_s_rate"] for r in ood_results])),
            "mean_fa_u_rate": float(np.mean([r["fa_u_rate"] for r in ood_results])),
            "mean_balanced_acc": float(np.mean([r["balanced_accuracy"] for r in ood_results])),
            "mean_auroc": float(np.mean([r["auroc"] for r in ood_results])),
            "mean_purity": float(np.mean([r["purity"] for r in ood_results])),
        }
    
    return {
        "global": {
            "total_samples": int(sum(r["n_total"] for r in analyzed)),
            "total_id": int(global_n_id),
            "total_ood": int(global_n_ood),
            "confusion_matrix": global_cm,
            "fr_s": int(global_fr_s),
            "fa_u": int(global_fa_u),
            "fr_s_rate": float(global_fr_s_rate),
            "fa_u_rate": float(global_fa_u_rate),
            "balanced_accuracy": float(global_balanced_acc),
            "macro_fr_s_rate": float(macro_fr_s_rate),
            "macro_fa_u_rate": float(macro_fa_u_rate),
            "macro_balanced_accuracy": float(macro_balanced_acc),
            "macro_auroc": float(macro_auroc),
            "macro_purity": float(macro_purity),
        },
        "worst_cases": {
            "worst_fr_s": {"combo_id": worst_fr_s["combo_id"], "fr_s_rate": worst_fr_s["fr_s_rate"]},
            "worst_fa_u": {"combo_id": worst_fa_u["combo_id"], "fa_u_rate": worst_fa_u["fa_u_rate"]},
            "worst_balanced_accuracy": {"combo_id": worst_balanced["combo_id"], "balanced_accuracy": worst_balanced["balanced_accuracy"]},
        },
        "best_cases": {
            "best_balanced_accuracy": {"combo_id": best_balanced["combo_id"], "balanced_accuracy": best_balanced["balanced_accuracy"]},
        },
        "by_benchmark": by_benchmark,
        "by_corruption": by_corruption,
        "by_ood_dataset": by_ood,
    }


def root_cause_analysis(results):
    """Analyze root causes: cosine separation vs KMeans boundary vs history effects."""
    analyzed = [r for r in results if r.get("status") == "analyzed"]
    
    if not analyzed:
        return {}
    
    # 1. Cosine-score separation quality
    # High AUROC but poor balanced_acc -> KMeans boundary issue
    # Low AUROC -> cosine separation issue
    separation_issues = []
    boundary_issues = []
    history_issues = []
    
    for r in analyzed:
        auroc = r["auroc"]
        bal_acc = r["balanced_accuracy"]
        fr_s_rate = r["fr_s_rate"]
        fa_u_rate = r["fa_u_rate"]
        
        # Score separation
        sep = r["score_separation"]
        overlap = sep["score_overlap"]
        
        # Classification
        if auroc < 0.7:
            separation_issues.append(r["combo_id"])
        elif auroc > 0.8 and bal_acc < 0.7:
            boundary_issues.append(r["combo_id"])
        elif auroc > 0.8 and bal_acc > 0.7 and (fr_s_rate > 0.3 or fa_u_rate > 0.3):
            # Good separation, good boundary, but still high errors -> history/pool effects
            history_issues.append(r["combo_id"])
    
    # 2. Temporal stability analysis
    # Check if errors spike at domain transitions
    temporal_instability = []
    for r in analyzed:
        step_errors = r.get("step_errors", {})
        if len(step_errors) > 1:
            fr_rates = [s["fr_s_rate"] for s in step_errors.values()]
            fa_rates = [s["fa_u_rate"] for s in step_errors.values()]
            if np.std(fr_rates) > 0.1 or np.std(fa_rates) > 0.1:
                temporal_instability.append(r["combo_id"])
    
    # 3. Per-class FR analysis
    class_fr_issues = []
    for r in analyzed:
        per_class = r.get("per_class_fr", {})
        if per_class:
            max_class_fr = max(v["fr_rate"] for v in per_class.values())
            if max_class_fr > 0.5:
                class_fr_issues.append({"combo_id": r["combo_id"], "max_class_fr": max_class_fr})
    
    return {
        "separation_issues": separation_issues,
        "boundary_issues": boundary_issues,
        "history_pool_issues": history_issues,
        "temporal_instability": temporal_instability,
        "class_fr_issues": class_fr_issues,
        "summary": {
            "n_separation_issues": len(separation_issues),
            "n_boundary_issues": len(boundary_issues),
            "n_history_issues": len(history_issues),
            "n_temporal_instability": len(temporal_instability),
            "n_class_fr_issues": len(class_fr_issues),
        }
    }