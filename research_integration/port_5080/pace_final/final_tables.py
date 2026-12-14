"""PACE final paper tables T1-T6 (spec P) from the committed stage CSVs (no recomputation; RTX 5080 numbers only).
Writes PACE_FINAL/paper_outputs/FINAL_TABLES.md and paper_outputs/tables/T{1..6}_*.csv.
  python -B -m research_integration.port_5080.pace_final.final_tables
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
PF = REPO / "research_integration/port_5080/PACE_FINAL"
OUT = PF / "paper_outputs"
CONF = {"imagenet_c": ["textures", "inaturalist", "sun", "ssb_hard", "ninco"],
        "laion_c": ["places365", "textures", "inaturalist", "sun", "ssb_hard", "ninco"]}
BN = {"imagenet_c": "ImageNet-C", "laion_c": "LAION-C"}
LAB = {"M0": "Source-only", "M1": "DOCO", "M2": "PACE core (F+K2)", "M3": "DINOv2-L", "M4": "DOCO+DINO", "M5": "PACE (F+K2+DINO)",
       "M6": "TRIADE+DINO", "M7": "TRIADE+K2+DINO"}
MD = []


def rd(p):
    return list(csv.DictReader(open(PF / p, encoding="utf-8")))


def f(x, d=2):
    return "" if x in ("", None) or (isinstance(x, float) and np.isnan(x)) else f"{float(x):.{d}f}"


def wcsv(name, rows):
    (OUT / "tables").mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(OUT / "tables" / name, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, lineterminator="\n"); w.writeheader(); w.writerows(rows)


def table(title, note, head, rows):
    MD.append(f"\n## {title}\n\n{note}\n\n| " + " | ".join(head) + " |\n|" + "---|" * len(head))
    MD.extend("| " + " | ".join(str(c) for c in r) + " |" for r in rows)


def t1():
    rows = [
        ("Backbone", "ViT-B/16 augreg2 in21k-ft-in1k, frozen; 8 prompt tokens"),
        ("Second encoder", "DINOv2-L/14 linear head (official), frozen, forward only"),
        ("DOCO (all arms)", "AdamW lr 0.1, wd 0.01; 50 bootstrap steps, 1 refine step/batch; FIFO 512, KMeans k 2; batch 64"),
        ("F (PACE)", "persistent AdamW state over batches and domains; refine lr x 6.5 (gamma); bootstrap native lr"),
        ("K2 (PACE)", "affine moment alignment of reconstructed CLS features; EMA rho 0.9, eps 1e-6, all 64 samples, stream-continual"),
        ("Fusion (PACE)", "cls: mean of log-softmax; det: RunningZ(lse ViT) + RunningZ(lse DINO), EMA 0.99, past batches"),
        ("TRIADE", "two prompts: PO_LR (class) + PO_LR_ALL (score), K2 on both, DINO fusion"),
        ("Data", "IN-C sev 5, 15 domains; LAION-C int 3, 6 domains; 6 OOD streams; 4992 known + 4992 unknown / domain"),
        ("Seeds / dev", "seeds 1-3 (prompt init); dev = IN-C places365 seed 1 (excluded from IN-C confirmatory means)"),
        ("Statistics", "cluster bootstrap over streams, B 10000, CI95; Holm over the primary family H1a-d, H2a/b, H3, H4a/b, H5a/b"),
        ("Machine", "RTX 5080 16 GiB, torch 2.11 cu128; 3060 numbers never mixed"),
    ]
    table("T1. Protocol and frozen parameters", "Source: `00_protocol/frozen_config.yaml` (locked 2026-11-25, amendments listed there).",
          ["Item", "Frozen value"], rows)
    wcsv("T1_protocol.csv", [{"item": a, "value": b} for a, b in rows])


def t2():
    R = rd("01_main/main_results_per_seed.csv")
    out = []
    for bn in ("imagenet_c", "laion_c"):
        for m in LAB:
            seeds = []
            for sd in ("1", "2", "3"):
                Q = [r for r in R if r["benchmark"] == bn and r["arm"] == m and r["seed"] == sd and r["ood"] in CONF[bn]]
                seeds.append([np.mean([float(r[k]) for r in Q]) for k in ("ACC", "AUROC", "H")])
            s = np.array(seeds)
            out.append({"benchmark": bn, "system": m, "label": LAB[m], **{k: s[:, i].mean() for i, k in enumerate(("ACC", "AUROC", "H"))},
                        **{f"{k}_sd_seeds": s[:, i].std(ddof=1) for i, k in enumerate(("ACC", "AUROC", "H"))}})
    rows = [[f"{x['system']} {x['label']}"] + [f"{f(y['ACC'])} / {f(y['AUROC'])} / {f(y['H'])} (±{f(y['H_sd_seeds'])})"
                                               for y in out if y["system"] == x["system"]] for x in out if x["benchmark"] == "imagenet_c"]
    table("T2. Main results", "ACC / AUROC / H (%), mean of seeds 1-3 (± = SD of H over seeds). IN-C: 5 confirmatory streams "
          "(15 domains each); LAION-C: 6 streams (6 domains each). Source: `01_main/main_results_per_seed.csv`.",
          ["System", "ImageNet-C", "LAION-C"], rows)
    wcsv("T2_main_results.csv", out)


def t3():
    R = [r for r in rd("paper_outputs/paired_statistical_tests.csv") if r["id"] != "secondary"]
    rows = []
    for r in R:
        scale = 100 if r["metric"] == "pairs" else 1
        mean = f(float(r["mean"]) * scale) if r["mean"] else ""
        ci = f"[{f(float(r['ci_lo']) * scale)}, {f(float(r['ci_hi']) * scale)}]" if r["ci_lo"] else ""
        if r["noninferior_margin"]:
            st = "non-inferior" if r["noninferior"] == "True" else "not shown"
        else:
            st = "supported" if r["supported"] == "True" else ("reversed (CI < 0)" if r["ci_hi"] and float(r["ci_hi"]) < 0 else "not supported")
        rows.append([r["id"], BN[r["benchmark"]], r["comparison"], r["metric"] + (" (%)" if scale == 100 else ""), mean, ci,
                     f(r["p_holm"], 4), st])
    table("T3. Paired statistical evidence (primary family, Holm)", "Δ = first − second; CI95 cluster bootstrap over streams "
          "(5 IN-C / 6 LAION-C clusters × 3 seeds; H3: 5 streams, seed 1); p floor 1e-4 (1/B). H5: non-inferiority margin −0.50 H. "
          "H2 tests routed-known K2 moments (P2) against all-target (P1) and matched-random (P5). Source: `paper_outputs/paired_statistical_tests.csv`.",
          ["H", "Benchmark", "Comparison", "Metric", "Δ", "CI95", "p Holm", "Status"], rows)
    wcsv("T3_paired_tests.csv", R)


def t4():
    R = rd("02_factorial/factorial_ablation.csv")
    cells = ["A000", "A100", "A010", "A110", "A001", "A101", "A011", "A111"]
    nm = {"A000": "DOCO", "A100": "F", "A010": "K2", "A110": "F+K2", "A001": "DINO", "A101": "F+DINO", "A011": "K2+DINO", "A111": "F+K2+DINO"}
    rows, out = [], []
    for c in cells:
        line = [f"{c} {nm[c]}"]
        for bn, sts in (("imagenet_c", "confirmatory"), ("laion_c", "confirmatory")):
            r = next(x for x in R if x["benchmark"] == bn and x["streams"] == sts and x["kind"] == "cell" and x["name"] == c)
            line.append(f"{f(r['ACC'])} / {f(r['AUROC'])} / {f(r['H'])}"); out.append({**r})
        rows.append(line)
    eff = [x for x in R if x["kind"] == "effect" and x["streams"] == "confirmatory" and x["metric"] == "H"]
    for name in dict.fromkeys(x["name"] for x in eff):
        rows.append([f"effect: {name} (ΔH)"] + [f(next((x["value"] for x in eff if x["benchmark"] == bn and x["name"] == name), ""))
                                              for bn in ("imagenet_c", "laion_c")])
        out += [x for x in eff if x["name"] == name]
    table("T4. Full factorial F × K2 × DINO", "Cells: ACC / AUROC / H (%), seeds 1-3, confirmatory streams. Effects: conditional main "
          "effects and interactions on H. Source: `02_factorial/factorial_ablation.csv`.", ["Cell / effect", "ImageNet-C", "LAION-C"], rows)
    wcsv("T4_factorial.csv", out)


def t5():
    R = rd("04_population/population_ablation.csv")
    desc = {"P0": "no K2 (F)", "P1": "all target samples (default)", "P2": "routed-known (DOCO routing)", "P3": "routed-rejected",
            "P4": "random, N matched per batch", "P5": "random, rate matched", "P6": "true known (ORACLE)", "P7": "true unknown (ORACLE)"}
    rows, out = [], []
    for p in desc:
        line = [f"{p} {desc[p]}"]
        for bn in ("imagenet_c", "laion_c"):
            Q = [r for r in R if r["benchmark"] == bn and r["arm"] == p and r["ood"] in CONF[bn]]
            v = {k: np.mean([float(r[k]) for r in Q]) for k in ("ACC", "AUROC", "H")}
            c = [float(r["contamination"]) for r in Q if r["contamination"] not in ("", "nan")]
            line.append(f"{f(v['ACC'])} / {f(v['AUROC'])} / {f(v['H'])}" + (f" (unk {100 * np.mean(c):.0f}%)" if c else ""))
            out.append({"benchmark": bn, "population": p, "description": desc[p], **v, "contamination": np.mean(c) if c else ""})
        rows.append(line)
    table("T5. K2 calibration population (F on, DINO off)", "ACC / AUROC / H (%), seeds 1-3, confirmatory streams; unk = unknown "
          "fraction of the moment population. ORACLE rows use labels and are diagnostic only. Source: `04_population/population_ablation.csv`. "
          "Exploratory E5A (seed 1, IN-C): all-target beats routed-known at every unknown ratio 0.10 / 0.25 / 0.50 "
          "(ΔH +0.43 / +0.51 / +0.34, CI > 0), see `TIER2_REPORT.md`.", ["Population", "ImageNet-C", "LAION-C"], rows)
    wcsv("T5_population.csv", out)


def t6():
    B = rd("08_efficiency/branch_efficiency.csv")
    T2 = {(r["benchmark"], r["system"]): r for r in csv.DictReader(open(OUT / "tables/T2_main_results.csv"))}
    hmap = {"DOCO+P1": "M1", "F+K2": "M2", "DOCO+DINOv2": "M4", "F+K2+DINOv2": "M5", "TRIADE+DINOv2+K2": "M7"}
    rows, out = [], []
    for r in B:
        if r["variant"] != "B0 native":
            continue
        m = hmap.get(r["system"])
        h = f(T2[("imagenet_c", m)]["H"]) if m else ""
        rows.append(["B0 native", r["system"], "2" if "TRIADE" in r["system"] else "1", f(r["s_per_domain"], 1),
                     f(r["rel_doco"]), f(r["vram_seq_gib"]), f(r["vram_par_gib"]), h])
        out.append({**r, "H_imagenet_c": h})
    S = rd("08_efficiency/e8_b1_summary.csv")
    for n in ("M7-B1 (TRIADE-B1+K2+DINO)", "M5 (PACE+DINO)"):
        r = next(x for x in S if x["streams"] == "confirmatory5" and x["system"] == n)
        rows.append(["B1 matched backward (seed 1)", n, "1 per batch", "", "", "", "", f(r["H"])])
        out.append({"variant": "B1", "system": n, "H_imagenet_c_seed1": r["H"]})
    d = next(x for x in S if x["streams"] == "confirmatory5" and x["system"].startswith("M5 (PACE+DINO) - M7-B1") and x["metric"] == "H")
    rows.append(["B1", "M5 − M7-B1 ΔH", "", "", "", "", "", f"{f(d['mean'])} [{f(d['ci_lo'])}, {f(d['ci_hi'])}]"])
    rows.append(["B2 matched wall clock", "TRIADE", "—", "226 (no refine) vs PACE 207", "", "", "", "infeasible, not run"])
    table("T6. Single vs dual branch: performance and cost", "B0: idle-GPU wall time per IN-C domain (9984 images, incl. loading) "
          "and peak reserved VRAM (sequential / parallel branches), H = T2 IN-C. B1: TRIADE trajectories refine on alternate batches "
          "(one backward per batch, as PACE), IN-C seed 1, 5 streams. B2: idle-GPU calibration 2026-11-29 (`08_efficiency/e8_b2_calibration.csv`): "
          "two TRIADE trajectories without any refinement already cost more than PACE, so no matched-wall-clock rate exists.",
          ["Budget", "System", "Backward / batch", "s / domain", "× DOCO", "VRAM seq (GiB)", "VRAM par (GiB)", "H IN-C"], rows)
    wcsv("T6_efficiency.csv", out)


def main():
    MD.append("# PACE final: paper tables T1-T6 (RTX 5080)\n\nGenerated by `pace_final/final_tables.py` from the committed stage CSVs.")
    for t in (t1, t2, t3, t4, t5, t6):
        t()
    (OUT / "FINAL_TABLES.md").write_text("\n".join(MD) + "\n", encoding="utf-8")
    print("\n".join(MD))


if __name__ == "__main__":
    main()
