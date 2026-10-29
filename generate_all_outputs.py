import sys
sys.path.insert(0, r"C:\Users\s2\cl try\DOCO\research_integration\native_kmeans_failure_audit")
from pathlib import Path
from audit_config import get_all_combinations, get_combination_id, OUTPUT_ROOT
from analyze_audit import analyze_all_combinations, compute_global_statistics, root_cause_analysis
from generate_outputs import generate_coverage_matrix, generate_routing_results, generate_routing_samples_npz, generate_heatmaps, generate_score_vs_kmeans, generate_audit_integrity, generate_readme

output_dir = Path(OUTPUT_ROOT)          # D:\DOCO_ROUTING_AUDIT (semua keluaran audit)
cache_dir = output_dir / "cache"        # cache dibaca dari root yang sama

# Find all completed combinations from cache files
cache_files = list(cache_dir.glob("*_cache.npz"))
combo_ids = [f.stem.replace("_cache", "") for f in cache_files]

# Get full combo info for these IDs
all_combos = get_all_combinations()
combos = [c for c in all_combos if get_combination_id(c) in combo_ids]

print(f"Found {len(combos)} completed combinations")

# Analyze
results = analyze_all_combinations(cache_dir, combos)
analyzed = [r for r in results if r.get("status") == "analyzed"]
print(f"Successfully analyzed: {len(analyzed)}")

global_stats = compute_global_statistics(results)
root_causes = root_cause_analysis(results)

# Generate outputs
generate_coverage_matrix(results, output_dir / "coverage_matrix.csv")
print("Generated coverage_matrix.csv")
generate_routing_results(results, output_dir / "routing_results.csv")
print("Generated routing_results.csv")
generate_routing_samples_npz(results, cache_dir, output_dir / "routing_samples.npz")
print("Generated routing_samples.npz")
generate_heatmaps(results, output_dir)
print("Generated heatmaps")
generate_score_vs_kmeans(results, cache_dir, output_dir)
print("Generated score_vs_kmeans.png")
generate_audit_integrity(results, cache_dir, output_dir)
print("Generated audit_integrity.json")
generate_readme(results, global_stats, root_causes, output_dir / "README.md")
print("Generated README.md")

print("\nAll outputs generated!")