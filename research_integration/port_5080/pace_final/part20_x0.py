"""PART 20 X0 (CPU): artefact inventory and parity gates of part20_k2x against the frozen posthoc outputs.
G-parity-K2  : F+K2 (M2) and F+K2+DINOv2 (M5) per domain == 01_main/main_results_per_domain.csv, max |dH| <= 1e-9.
G-parity-pop : P1, P2, P6, P7 == _posthoc E4 per domain and 04_population/population_ablation.csv (<= 1e-6).
G-parity-mode: mean / std == _posthoc E11 C1 / C2 per domain and 11_calibration/calibration_alternatives.csv (<= 1e-6).
G-int1       : PACE (F+K2+DINOv2) on LAION-C int 1, seeds 1-3 == SM15 STAGE2 (73.06 / 86.75 / 79.02, <= 0.01).
  python -B -m research_integration.port_5080.pace_final.part20_x0 [--jobs 8]
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from research_integration.port_5080.pace_final import part20_k2x as X

OUT = X.MIR / "20_part20"
PH_DIR = Path(os.environ["VRDD_5080_ROOT"]) / "PACE_FINAL_EXPERIMENTS" / "_posthoc"


def inventory():
    inv = {"benchmarks": {}, "missing": []}
    for bn in ("imagenet_c", "laion_c", "laion_c_i1"):
        b = X.BENCH[bn]; n = {"A0": 0, "PO_LR": 0, "PO_LR_ALL": 0, "DINO": 0, "labels_batchidx": 0}; tot = 0
        for st in X.ST:
            for sd in (1, 2, 3):
                for k in X.keys(bn):
                    tot += 1
                    a0 = (b["p1"] / st / "domains" / k / "samples.npz") if sd == 1 else (b["runs"] / b["tags"][sd] / st / "A0" / k / "outputs.npz")
                    ok = {"A0": a0.is_file() and (sd == 1 or (a0.parent / "COMPLETE.json").is_file())}
                    for arm in ("PO_LR", "PO_LR_ALL"):
                        dd = b["runs"] / b["tags"][sd] / st / arm / k
                        ok[arm] = (dd / "COMPLETE.json").is_file() and (dd / "outputs.npz").is_file()
                    ok["DINO"] = (b["dino"] / st / f"{k}.npz").is_file()
                    smp = b["p1"] / st / "domains" / k / "samples.npz"
                    ok["labels_batchidx"] = smp.is_file()
                    for kk, v in ok.items():
                        n[kk] += int(v)
                        if not v:
                            inv["missing"].append(f"{bn} {st} s{sd} {k} {kk}")
        inv["benchmarks"][bn] = {"expected_per_item": tot, **n}
    if inv["missing"]:
        # compress: A0 int-1 seeds 2-3 never existed (SM15 stage 2 ran only the PO_LR arms)
        inv["missing_summary"] = {}
        for m in inv["missing"]:
            bn, st, sd, k, kk = m.split()
            key = f"{bn} {sd} {kk}"
            inv["missing_summary"][key] = inv["missing_summary"].get(key, 0) + 1
    return inv


def worker(job):
    bn, st, sd = job
    i1 = bn == "laion_c_i1"
    need = ("L1", "Ld") if i1 else ("L1", "Ld")
    K = {"M2": X.K2X(), "M5": X.K2X(), "P2": X.K2X(), "P6": X.K2X(), "P7": X.K2X(), "C1": X.K2X(mode="mean"), "C2": X.K2X(mode="std")}
    fu = X.Fuse()
    rows = []
    for di, k in enumerate(X.keys(bn)):
        d = X.load(bn, st, sd, k, need)
        y, L1, Ld = d["y"], d["L1"], d["Ld"]
        nb = len(y) // 64; kn = y >= 0
        f1 = X.feat(L1)
        r = {"benchmark": bn, "stream": st, "seed": sd, "domain_index": di, "domain": k[3:]}
        K2 = X.to_logit(K["M2"](f1))
        r.update({f"M2|{m}": v for m, v in X.met(X.logsm(K2), X.lse(K2), y).items()})
        K5 = X.to_logit(K["M5"](f1))
        c, s = fu(K5, Ld)
        r.update({f"M5|{m}": v for m, v in X.met(c, s, y).items()})
        if not i1:
            u1 = d["used1"].reshape(nb, 64); knb = kn.reshape(nb, 64)
            for p, msk in (("P2", list(u1)), ("P6", list(knb)), ("P7", list(~knb))):
                Kp = X.to_logit(K[p](f1, msk, msk))
                r.update({f"{p}|{m}": v for m, v in X.met(X.logsm(Kp), X.lse(Kp), y).items()})
            for cc in ("C1", "C2"):
                Kc = X.to_logit(K[cc](f1))
                r.update({f"{cc}|{m}": v for m, v in X.met(X.logsm(Kc), X.lse(Kc), y).items()})
        rows.append(r)
    return rows


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    inv = inventory()
    (OUT / "X0_INVENTORY.json").write_text(json.dumps(inv, indent=1))
    jobs = [(bn, st, sd) for bn in ("imagenet_c", "laion_c", "laion_c_i1") for st in X.ST for sd in (1, 2, 3)]
    rows = []
    with ProcessPoolExecutor(a.jobs) as ex:
        for rr in ex.map(worker, jobs):
            rows += rr
    X.wcsv(OUT / "X0_parity_rows.csv", rows)
    G = {}
    # ---- G-parity-K2 vs 01_main per domain
    ref = {}
    with open(X.MIR / "01_main/main_results_per_domain.csv") as f:
        for r in csv.DictReader(f):
            if r["arm"] in ("M2", "M5"):
                ref[(r["benchmark"], r["ood"], int(r["seed"]), int(r["domain_position"]), r["arm"])] = float(r["H"])
    dmax, n = 0.0, 0
    for r in rows:
        if r["benchmark"] == "laion_c_i1":
            continue
        for arm in ("M2", "M5"):
            kk = (r["benchmark"], r["stream"], r["seed"], r["domain_index"], arm)
            if kk in ref:
                dmax = max(dmax, abs(r[f"{arm}|h"] - ref[kk])); n += 1
    G["G-parity-K2"] = {"max_abs_dH": dmax, "n_cells": n, "expected": 2 * 3 * (6 * 15 + 6 * 6), "pass": dmax <= 1e-9 and n == 2 * 3 * (6 * 15 + 6 * 6)}
    # ---- per-domain posthoc E4 / E11
    ph = {}
    for fj in PH_DIR.glob("*.json"):
        for r in json.loads(fj.read_text())["rows"]:
            if (r["experiment"], r["arm"]) in {("E4", "P1"), ("E4", "P2"), ("E4", "P6"), ("E4", "P7"), ("E11", "C1"), ("E11", "C2")}:
                ph[(r["benchmark"], r["stream"], r["seed"], r["domain_index"], r["arm"])] = r
    for gname, arms in (("G-parity-pop", {"P1": "M2", "P2": "P2", "P6": "P6", "P7": "P7"}), ("G-parity-mode", {"C1": "C1", "C2": "C2"})):
        dm, nn = 0.0, 0
        for r in rows:
            if r["benchmark"] == "laion_c_i1":
                continue
            for parm, mine in arms.items():
                q = ph.get((r["benchmark"], r["stream"], r["seed"], r["domain_index"], parm))
                if q is None:
                    continue
                for m in ("acc", "auroc", "h"):
                    dm = max(dm, abs(r[f"{mine}|{m}"] - q[m]))
                nn += 1
        # aggregated CSV (per benchmark x stream, mean over seeds and domains)
        csvf = X.MIR / ("04_population/population_ablation.csv" if gname == "G-parity-pop" else "11_calibration/calibration_alternatives.csv")
        da = 0.0; na = 0
        with open(csvf) as f:
            for q in csv.DictReader(f):
                if q["arm"] not in arms:
                    continue
                sel = [r for r in rows if r["benchmark"] == q["benchmark"] and r["stream"] == q["ood"]]
                for m, M in (("acc", "ACC"), ("auroc", "AUROC"), ("h", "H")):
                    da = max(da, abs(np.mean([r[f"{arms[q['arm']]}|{m}"] for r in sel]) - float(q[M])))
                na += 1
        exp = len(arms) * 3 * (6 * 15 + 6 * 6)
        G[gname] = {"max_abs_per_domain_vs_posthoc": dm, "n_domain_cells": nn, "expected": exp, "max_abs_vs_csv": da, "n_csv_rows": na,
                    "pass": dm <= 1e-6 and da <= 1e-6 and nn == exp}
    # ---- G-int1
    sel = [r for r in rows if r["benchmark"] == "laion_c_i1"]
    got = {m: float(np.mean([r[f"M5|{m}"] for r in sel])) for m in ("acc", "auroc", "h")}
    refv = {"acc": 73.06, "auroc": 86.75, "h": 79.02}
    G["G-int1"] = {"got": got, "ref_STAGE2": refv, "n_domain_rows": len(sel),
                   "pass": len(sel) == 108 and all(abs(round(got[m], 2) - refv[m]) <= 0.01 for m in refv)}
    G["commit"] = X.git_head()
    (OUT / "X0_GATES.json").write_text(json.dumps(G, indent=1))
    print(json.dumps(G, indent=1))


if __name__ == "__main__":
    main()
