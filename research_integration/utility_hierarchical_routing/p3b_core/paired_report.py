"""Prioritised P3b paired comparisons (EXPLORATORY, DEV): held-out metrics + admission composition per arm."""
import csv
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
DOMAINS = ("shot_noise", "defocus_blur", "glass_blur")
PAIRS = (("GH_K", "GEO_K"), ("GHU_K", "GU_K"), ("GH_K", "GFLAT_K"), ("GH_K", "GSHUF_K"), ("GHU_K", "GH_K"), ("GU_K", "GEO_K"),
         ("GH_K", "NATIVE"), ("GHU_K", "NATIVE"), ("GEO_K", "NATIVE"), ("RANDOM_K", "NATIVE"))
COMP = ("admitted", "admitted_unknown", "admitted_known", "admitted_known_wrong_leaf", "fallback_fill", "eligible_used", "overlap_native",
        "distinct_groups3", "distinct_true_classes")


def main():
    boot = {(r["comparison"], r["metric"], r["scope"]): r for r in csv.DictReader(open(HERE / "P3B_PAIRED_BOOTSTRAP.csv", encoding="utf-8"))}
    comp = defaultdict(lambda: defaultdict(float))
    support = defaultdict(list)
    for d in DOMAINS:
        for r in csv.DictReader(open(HERE / "dev" / d / "steps.csv", encoding="utf-8")):
            for k in COMP:
                comp[(d, r["arm"])][k] += float(r[k])
            support[(d, r["arm"])].append(float(r["mean_support"]))
    rows = []
    for a, b in PAIRS:
        for scope in DOMAINS + ("macro",):
            ds = DOMAINS if scope == "macro" else (scope,)
            row = {"pair": f"{a} - {b}", "scope": scope}
            for m in ("h", "acc", "auroc", "fa_u"):
                x = boot.get((f"{a}-{b}", m, scope))
                if x:
                    row[f"d{m}_pp"] = 100 * float(x["estimate"])
                    if m == "h":
                        row["dh_ci95_pp"] = f"[{100 * float(x['ci95_lo']):+.2f}, {100 * float(x['ci95_hi']):+.2f}]"
            for k in COMP:
                row[f"{k}_{a}"] = sum(comp[(d, a)][k] for d in ds)
                row[f"{k}_{b}"] = sum(comp[(d, b)][k] for d in ds)
            row[f"mean_support_{a}"] = sum(sum(support[(d, a)]) / len(support[(d, a)]) for d in ds) / len(ds)
            row[f"mean_support_{b}"] = sum(sum(support[(d, b)]) / len(support[(d, b)]) for d in ds) / len(ds)
            rows.append(row)
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with (HERE / "P3B_PAIRED_REPORT.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print("pair | scope | dH pp [CI] | dACC | dAUROC | dFA_U || unknown a/b | wrong-leaf a/b | fallback a/b | overlap_native a/b | groups a/b")
    for r in rows:
        a, b = r["pair"].split(" - ")
        print(f"{r['pair']:<18} {r['scope']:<12} {r.get('dh_pp', float('nan')):+.2f} {r.get('dh_ci95_pp', '')} {r.get('dacc_pp', float('nan')):+.2f} "
              f"{r.get('dauroc_pp', float('nan')):+.2f} {r.get('dfa_u_pp', float('nan')):+.2f} || {r[f'admitted_unknown_{a}']:.0f}/{r[f'admitted_unknown_{b}']:.0f} "
              f"{r[f'admitted_known_wrong_leaf_{a}']:.0f}/{r[f'admitted_known_wrong_leaf_{b}']:.0f} {r[f'fallback_fill_{a}']:.0f}/{r[f'fallback_fill_{b}']:.0f} "
              f"{r[f'overlap_native_{a}']:.0f}/{r[f'overlap_native_{b}']:.0f} {r[f'distinct_groups3_{a}']:.0f}/{r[f'distinct_groups3_{b}']:.0f}")


if __name__ == "__main__":
    main()
