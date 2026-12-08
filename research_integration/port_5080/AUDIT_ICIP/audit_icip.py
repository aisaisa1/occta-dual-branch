"""ICIP number audit (CPU only, read-only on committed 5080 result files).
  python audit_icip.py <PACE_FINAL dir of occta/setup-5080 checkout> <port_5080 dir of the same checkout>
Writes summary_mean_std.csv and audit_numbers.json next to this script.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

PF, P5 = Path(sys.argv[1]), Path(sys.argv[2])
OUT = Path(__file__).resolve().parent
TOL = 0.01

# reference numbers as printed in PACE_sempro_v11 (slides 43, 50, 53, 55)
REF = {
    ("imagenet_c", "DOCO+P1"): (65.02, 83.53, 72.73), ("laion_c", "DOCO+P1"): (22.08, 60.37, 30.66),
    ("imagenet_c", "F"): (66.25, 83.39, 73.46), ("laion_c", "F"): (24.51, 63.25, 33.04),
    ("imagenet_c", "F+K2"): (66.32, 85.11, 74.20), ("laion_c", "F+K2"): (24.63, 63.99, 33.36),
    ("imagenet_c", "w/o D-det"): (70.79, 85.11, 76.92), ("laion_c", "w/o D-det"): (27.40, 63.99, 34.53),
    ("imagenet_c", "w/o D-cls"): (66.32, 86.54, 74.79), ("laion_c", "w/o D-cls"): (24.63, 64.14, 33.40),
    ("imagenet_c", "w/o F"): (70.36, 86.23, 77.18), ("laion_c", "w/o F"): (26.26, 62.15, 33.64),
    ("imagenet_c", "w/o K2"): (70.70, 85.70, 77.16), ("laion_c", "w/o K2"): (27.27, 63.97, 34.82),
    ("imagenet_c", "PACE"): (70.79, 86.54, 77.57), ("laion_c", "PACE"): (27.40, 64.14, 35.03),
    ("imagenet_c", "DOCO+DINOv2"): (None, None, 76.84), ("laion_c", "DOCO+DINOv2"): (None, None, 33.32),
}
REF_SD = {("imagenet_c", "PACE"): (0.06, 0.05, 0.05), ("laion_c", "PACE"): (0.17, 0.53, 0.20)}
REF_CLOSED = {"DOCO+P1": (65.00, 40.03, 35.24, 27.60, 24.28, 38.43), "F+K2": (65.73, 40.21, 36.71, 28.89, 26.69, 39.65),
              "DINOv2-L": (62.23, 52.20, 57.02, 59.24, 18.70, 49.88), "DOCO+DINOv2": (70.22, 51.37, 53.51, 55.55, 26.92, 51.51),
              "F+K2+DINOv2": (70.33, 51.67, 55.89, 57.31, 28.28, 52.69)}
MAIN = {"M1": "DOCO+P1", "M2": "F+K2", "M4": "DOCO+DINOv2", "M5": "PACE", "M0": "Source-only ViT", "M3": "DINOv2-L",
        "M6": "TRIADE+DINOv2", "M7": "TRIADE+K2+DINOv2"}
ABL = {"F": "F", "F+K2": "F+K2", "DOCO+P1": "DOCO+P1", "DOCO+DINOv2": "DOCO+DINOv2", "F+K2+DINOv2": "PACE",
       "F+DINOv2": "w/o K2", "DOCO+K2+DINOv2": "w/o F", "F+K2+DINOv2 det-only": "w/o D-cls",
       "F+K2+DINOv2 cls-only": "w/o D-det"}

rows, notes = [], {"mismatch": [], "missing_per_seed": []}


def cmp(bench, cfg, mean, src):
    ref = REF.get((bench, cfg))
    if ref is None:
        return ""
    d = [None if r is None else round(m - r, 4) for m, r in zip(mean, ref)]
    bad = [(n, x) for n, x in zip(("ACC", "AUROC", "H"), d) if x is not None and abs(x) > TOL]
    if bad:
        notes["mismatch"].append({"benchmark": bench, "config": cfg, "source": src, "diff": bad})
    return "OK" if not bad else "DIFF " + "; ".join(f"{n} {x:+.4f}" for n, x in bad)


# 1) main arms: per-seed macro average over all (stream, domain) rows, then mean +- sd over seeds
per = list(csv.DictReader(open(PF / "01_main/main_results_per_domain.csv")))
for arm, cfg in MAIN.items():
    for bench in ("imagenet_c", "laion_c"):
        for scope in ("all6", "confirmatory"):
            if scope == "confirmatory" and bench == "laion_c":
                continue
            seeds = {}
            for r in per:
                if r["arm"] != arm or r["benchmark"] != bench:
                    continue
                if scope == "confirmatory" and r["dev_stream"] == "True":
                    continue
                seeds.setdefault(r["seed"], []).append([float(r["ACC"]), float(r["AUROC"]), float(r["H"])])
            M = np.array([np.mean(v, 0) for _, v in sorted(seeds.items())])
            n_units = {s: len(v) for s, v in seeds.items()}
            mean, sd0, sd1 = M.mean(0), M.std(0, ddof=0), M.std(0, ddof=1)
            st = cmp(bench, cfg, mean, "01_main/main_results_per_domain.csv") if scope == "all6" else ""
            rows.append({"benchmark": bench, "config": cfg, "arm_id": arm, "scope": scope, "n_seeds": len(M),
                         "units_per_seed": "/".join(str(n_units[s]) for s in sorted(n_units)),
                         "ACC_mean": mean[0], "ACC_sd": sd1[0], "AUROC_mean": mean[1], "AUROC_sd": sd1[1],
                         "H_mean": mean[2], "H_sd": sd1[2], "sd_ddof": 1, "H_sd_ddof0": sd0[2],
                         "per_seed_H": ";".join(f"{x:.4f}" for x in M[:, 2]),
                         "source": "PACE_FINAL/01_main/main_results_per_domain.csv", "check_vs_deck": st})
            if bench == "imagenet_c" and cfg == "DOCO+DINOv2" and scope == "all6":
                notes["doco_dino_inc"] = {"ACC": mean[0], "AUROC": mean[1], "H": mean[2], "ACC_sd": sd1[0], "AUROC_sd": sd1[1]}
            if bench == "laion_c" and cfg == "DOCO+DINOv2":
                notes["doco_dino_laion"] = {"ACC": mean[0], "AUROC": mean[1], "H": mean[2], "ACC_sd": sd1[0], "AUROC_sd": sd1[1]}

# cross-check against the committed summary (sd convention)
summ = {(r["benchmark"], r["arm"]): r for r in csv.DictReader(open(PF / "01_main/main_summary.csv")) if r["ood"] == "avg"}
for r in rows:
    s = summ.get((r["benchmark"], r["arm_id"]))
    if s and r["scope"] == "all6":
        r["summary_csv_H_mean_diff"] = round(r["H_mean"] - float(s["H_mean"]), 6)
        r["summary_csv_H_sd"] = float(s["H_sd"])

# 2) ablation rows: only seed means are committed (TABLES_PART2_5080.json); no per-seed values
t2 = json.load(open(P5 / "TABLES_PART2_5080.json"))
fac = {(r["benchmark"], r["name"]): r for r in csv.DictReader(open(PF / "02_factorial/factorial_ablation.csv")) if r["kind"] == "cell"}
CELL = {"DOCO+P1": "A000", "F": "A100", "F+K2": "A110", "DOCO+DINOv2": "A001", "w/o K2": "A101", "w/o F": "A011", "PACE": "A111"}
for key, cfg in ABL.items():
    for bench, tab in (("imagenet_c", "table1"), ("laion_c", "table2")):
        m = [t2[tab][f"{key}|avg|{x}"] for x in ("acc", "auroc", "h")]
        st = cmp(bench, cfg, m, "TABLES_PART2_5080.json") if cfg in ("F", "w/o K2", "w/o F", "w/o D-cls", "w/o D-det") else ""
        fc = fac.get((bench, CELL.get(cfg, "")))
        fdiff = "" if fc is None else round(max(abs(m[i] - float(fc[c])) for i, c in enumerate(("ACC", "AUROC", "H"))), 6)
        rows.append({"benchmark": bench, "config": cfg, "arm_id": key, "scope": "all6", "n_seeds": 3, "units_per_seed": "",
                     "ACC_mean": m[0], "ACC_sd": "", "AUROC_mean": m[1], "AUROC_sd": "", "H_mean": m[2], "H_sd": "",
                     "sd_ddof": "", "per_seed_H": "NOT COMMITTED", "source": f"port_5080/TABLES_PART2_5080.json:{tab}",
                     "check_vs_deck": st, "factorial_cell_maxdiff": fdiff})
        if cfg in ("F", "w/o K2", "w/o F", "w/o D-cls", "w/o D-det"):
            notes["missing_per_seed"].append(f"{bench} {cfg}")

# 3) closed-set: per-seed column means committed (TABLES_PART3_5080.json table3_per_seed)
t3 = json.load(open(P5 / "TABLES_PART3_5080.json"))
COLS = ["IN-C", "IN-A", "IN-R", "IN-Sketch", "IN-L", "avg"]
cfgs = sorted({k.split("|")[0] for k in t3["table3_per_seed"]})
for cfg in cfgs:
    for i, c in enumerate(COLS):
        v = np.array(t3["table3_per_seed"][f"{cfg}|{c}"], float)
        ref = REF_CLOSED.get(cfg)
        st = ""
        if ref is not None:
            d = v.mean() - ref[i]
            st = "OK" if abs(d) <= TOL else f"DIFF {d:+.4f}"
            if abs(d) > TOL:
                notes["mismatch"].append({"benchmark": "closed " + c, "config": cfg, "diff": round(d, 4)})
        rows.append({"benchmark": "closed_" + c, "config": cfg, "arm_id": cfg, "scope": "closed", "n_seeds": len(v),
                     "units_per_seed": "", "ACC_mean": v.mean(), "ACC_sd": v.std(ddof=1), "AUROC_mean": "", "AUROC_sd": "",
                     "H_mean": "", "H_sd": "", "sd_ddof": 1, "per_seed_H": ";".join(f"{x:.4f}" for x in v),
                     "source": "port_5080/TABLES_PART3_5080.json:table3_per_seed", "check_vs_deck": st})

# PACE sd vs deck (+- in slide 43)
for bench in ("imagenet_c", "laion_c"):
    r = next(x for x in rows if x["benchmark"] == bench and x["config"] == "PACE" and x["scope"] == "all6" and x["arm_id"] == "M5")
    notes.setdefault("pace_sd", {})[bench] = {"computed_ddof1": [r["ACC_sd"], r["AUROC_sd"], r["H_sd"]], "deck": REF_SD[(bench, "PACE")]}

keys = []
for r in rows:
    for k in r:
        if k not in keys:
            keys.append(k)
with open(OUT / "summary_mean_std.csv", "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=keys, lineterminator="\n"); w.writeheader()
    for r in rows:
        w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})
with open(OUT / "audit_numbers.json", "w", newline="\n") as fh:
    json.dump(notes, fh, indent=1, default=float)
print(json.dumps(notes, indent=1, default=float))
