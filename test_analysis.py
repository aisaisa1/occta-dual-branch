import sys
sys.path.insert(0, r"C:\Users\s2\cl try\DOCO\research_integration\native_kmeans_failure_audit")
from pathlib import Path
from audit_config import get_all_combinations, get_combination_id, OUTPUT_ROOT
from analyze_audit import analyze_all_combinations, compute_global_statistics, root_cause_analysis

cache_dir = Path(OUTPUT_ROOT) / "cache"   # D:\DOCO_ROUTING_AUDIT\cache
combos = get_all_combinations()[:3]
results = analyze_all_combinations(cache_dir, combos)
for r in results:
    print(f'{r["combo_id"]}: status={r.get("status")}, fr_s={r.get("fr_s_rate", 0):.2%}, fa_u={r.get("fa_u_rate", 0):.2%}, bal_acc={r.get("balanced_accuracy", 0):.2%}, auroc={r.get("auroc", 0):.2%}')

global_stats = compute_global_statistics(results)
print("\nGlobal stats:")
print(f'  Total samples: {global_stats["global"]["total_samples"]}')
print(f'  FR_S rate: {global_stats["global"]["fr_s_rate"]:.2%}')
print(f'  FA_U rate: {global_stats["global"]["fa_u_rate"]:.2%}')
print(f'  Balanced Acc: {global_stats["global"]["balanced_accuracy"]:.2%}')
print(f'  Macro AUROC: {global_stats["global"]["macro_auroc"]:.2%}')

root_causes = root_cause_analysis(results)
print("\nRoot causes:")
for k, v in root_causes["summary"].items():
    print(f'  {k}: {v}')