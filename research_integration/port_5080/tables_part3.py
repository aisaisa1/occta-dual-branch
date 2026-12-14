"""Part 3 tables (CPU, read-only; PART3_5080_PROMPT.md, Tahap 3): Table 3 closed-set ACC with IN-C, IN-A, IN-R, IN-Sketch, IN-L, Avg.

tables_part2.py is imported, not changed. IN-C column = tables_part2.stream_seed("closed", ...) on the Part 1 closed runs
(Gate 4: identical to TABLES_PART2_5080.json table3). The new columns use the same K2 object / constants (final_tables_k2.K2)
and the same class fusion (logsm K2(ViT) + logsm DINO) / 2. K2 is carried across the six IN-L domains; IN-A/R/Sketch are one
domain each with a fresh K2. The final 8-sample batch is processed like every other (K2 chunks of 64).
Cell = mean over domains per seed, then mean over seeds 1-3 (std across seeds in the JSON).
Roots: $VRDD_5080_ROOT/work_closed_p3 (P1CLOSED_<ds>/P1, <ds>/DOCO_SM/runs, P1CLOSED_SOURCE_<ds>), DINO $DB0_OUT/dinov2_l14_lc/closed_p3/<ds>.
  PYTHONIOENCODING=utf-8 python -B -m research_integration.port_5080.tables_part3 > research_integration/port_5080/TABLES_PART3_5080.md
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

from research_integration.port_5080 import tables_part2 as T2
from research_integration.port_5080.p3_common import DS as P3DS
from research_integration.dual_backbone.final_system import logsm
from research_integration.strong_method.diag.final_tables_k2 import K2

REPO = T2.REPO
BASE = Path(os.environ["VRDD_5080_ROOT"]) / "work_closed_p3"
DINO = T2._DINO / "closed_p3"
OUT = REPO / "research_integration/port_5080/TABLES_PART3_5080.json"
REF2 = REPO / "research_integration/port_5080/TABLES_PART2_5080.json"
ROWS = ["DOCO+P1", "DINOv2-L", "F", "F+K2", "DOCO+DINOv2", "F+DINOv2", "F+K2+DINOv2"]
LABEL = {"F+K2+DINOv2": "F+K2+DINOv2 (PACE)"}
COLS = {"IN-A": "imagenet_a", "IN-R": "imagenet_r", "IN-Sketch": "imagenet_sketch", "IN-L": "imagenet_l"}
TAGS = {1: "main", 2: "seed2", 3: "seed3"}
STREAM = "places365"
MISSING = []


def load_run(ds, seed, arm, k):
    d = BASE / ds / "DOCO_SM" / "runs" / TAGS[seed] / STREAM / arm / k
    c = d / "COMPLETE.json"
    if not c.is_file() or not json.loads(c.read_text()).get("complete"):
        return None
    return np.load(d / "outputs.npz")


def load_a0(ds, seed, k):
    if seed == 1:
        f = BASE / f"P1CLOSED_{ds}" / "P1" / STREAM / "domains" / k / "samples.npz"
        return np.load(f) if f.is_file() else None
    return load_run(ds, seed, "A0", k)


def dataset_seed(ds, seed):
    """Per-domain ACC rows for one Part 3 dataset and seed (K2 continual across the dataset's domains)."""
    keys = [f"{i:02d}_{c}" for i, c in enumerate(P3DS[ds]["domains"])]
    k1 = K2()
    rows = []
    for k in keys:
        za, zf, fd = load_a0(ds, seed, k), load_run(ds, seed, "PO_LR", k), DINO / ds / f"{k}.npz"
        if za is None or zf is None or not fd.is_file():
            MISSING.append(f"{ds} s{seed} {k}: A0={za is not None} PO_LR={zf is not None} DINO={fd.is_file()}")
            return None
        y = zf["labels"]; zd = np.load(fd)
        assert len(y) == P3DS[ds]["n"], (ds, seed, k, len(y))
        assert np.array_equal(za["labels"], y) and np.array_equal(zd["labels"], y), (ds, seed, k)
        L0, L1, Ld = za["logits"], zf["logits"], zd["logits"]
        K1 = k1(L1)
        lpd = logsm(Ld)
        cls = {"DOCO+P1": logsm(L0), "DINOv2-L": lpd, "F": logsm(L1), "F+K2": logsm(K1),
               "DOCO+DINOv2": (logsm(L0) + lpd) / 2, "F+DINOv2": (logsm(L1) + lpd) / 2, "F+K2+DINOv2": (logsm(K1) + lpd) / 2}
        kn = y >= 0
        r = {"domain": k}
        for a, c in cls.items():
            r[f"{a}|acc"] = 100 * float((c.argmax(1)[kn] == y[kn]).mean())
        rows.append(r)
    return rows


def seed_means(per_seed, a):
    return [float(np.mean([r[f"{a}|acc"] for r in per_seed[sd]])) for sd in (1, 2, 3)]


def paired(per_seed, a, b):
    d = np.array([r[f"{a}|acc"] - r[f"{b}|acc"] for sd in (1, 2, 3) for r in per_seed[sd]])
    p = float(wilcoxon(d).pvalue) if not np.allclose(d, 0) else 1.0
    return {"dacc": float(d.mean()), "wins": int((d > 0).sum()), "n": int(len(d)), "p": p}


def main():
    P = print
    inc = {sd: T2.stream_seed("closed", "closed", sd) for sd in (1, 2, 3)}
    new = {col: {sd: dataset_seed(ds, sd) for sd in (1, 2, 3)} for col, ds in COLS.items()}
    per = {"IN-C": inc, **new}
    ok = {col: all(v[sd] is not None for sd in (1, 2, 3)) for col, v in per.items()}
    cells, std, seeds = {}, {}, {}
    for a in ROWS:
        for col in per:
            if ok[col]:
                s = seed_means(per[col], a)
                cells[(a, col)], std[(a, col)], seeds[(a, col)] = float(np.mean(s)), float(np.std(s, ddof=1)), s
            else:
                cells[(a, col)] = std[(a, col)] = seeds[(a, col)] = None
        v = [cells[(a, col)] for col in per]
        cells[(a, "avg")] = float(np.mean(v)) if all(x is not None for x in v) else None
        if cells[(a, "avg")] is not None:
            sa = [float(np.mean([seeds[(a, col)][i] for col in per])) for i in range(3)]
            std[(a, "avg")], seeds[(a, "avg")] = float(np.std(sa, ddof=1)), sa
        else:
            std[(a, "avg")] = seeds[(a, "avg")] = None
    P(f"# Bagian 3: Tabel 3 closed-set lengkap ({T2.MACHINE}, seed 1–3)\n")
    P("Dihasilkan oleh research_integration/port_5080/tables_part3.py (mengimpor tables_part2.py). Semua angka dari satu mesin. "
      "Sel = rata-rata domain per seed, lalu rata-rata 3 seed (std antar-seed di JSON). Avg. = rata-rata lima kolom. "
      "Di closed-set TRIADE = F (cabang deteksi tidak dipakai). **Tebal** = terbaik, <u>garis bawah</u> = kedua.\n")
    if MISSING or T2.MISSING:
        P("**Input belum lengkap (sel terkait dikosongkan):**\n\n" + "\n".join(f"- {m}" for m in sorted(set(MISSING + T2.MISSING))) + "\n")
    hdr = list(per) + ["avg"]
    P("## Table 3. Accuracy (%) under the closed-set setting\n")
    P("| Method | IN-C | IN-A | IN-R | IN-Sketch | IN-L | Avg. |\n|---|---|---|---|---|---|---|")
    mk = {j: T2.mark([cells[(a, j)] for a in ROWS]) for j in hdr}
    for i, a in enumerate(ROWS):
        P(f"| {LABEL.get(a, a)} | " + " | ".join(mk[j][i] for j in hdr) + " |")
    P("\nDomain per kolom: IN-C 15 korupsi (severity 5, 9.984 sampel/domain, Bagian 1); IN-A, IN-R, IN-Sketch 1 domain × 5.000 "
      "(79 batch, batch terakhir 8; amandemen P3A-1); IN-L 6 korupsi LAION-C intensity 3 × 4.992 (78 batch, drop_last native).")
    # Gate 4
    gate4 = None
    if REF2.is_file():
        r3 = json.loads(REF2.read_text())["table3"]
        dif = [abs(cells[(a, "IN-C")] - r3[f"{a}|IN-C"]) for a in ROWS if r3.get(f"{a}|IN-C") is not None and cells[(a, "IN-C")] is not None]
        mx = max(dif) if dif else float("nan")
        gate4 = {"cells": len(dif), "max_abs_diff": mx, "pass": bool(dif) and len(dif) == len(ROWS) and mx == 0.0}
        P(f"\n**Gate 4 (parity IN-C vs TABLES_PART2_5080.json):** {len(dif)} sel, max |selisih| = {mx:.4f} -> "
          f"{'PASS' if gate4['pass'] else 'FAIL'}")
    # sanity
    P("\n## Sanity (hanya dilaporkan)\n")
    P("DOCO+P1 vs Source (seed 1, rata-rata domain):\n\n| Kolom | Source ACC | DOCO+P1 ACC | Δ |\n|---|---|---|---|")
    sanity = {}
    for col, ds in COLS.items():
        f = BASE / f"P1CLOSED_SOURCE_{ds}" / "SOURCE_MANIFEST.json"
        src = 100 * json.loads(f.read_text())["mean_acc"] if f.is_file() else None
        doco = seeds[("DOCO+P1", col)][0] if seeds[("DOCO+P1", col)] else None
        sanity[col] = {"source": src, "doco_p1_s1": doco}
        P(f"| {col} | {'–' if src is None else f'{src:.2f}'} | {'–' if doco is None else f'{doco:.2f}'} | "
          f"{'–' if None in (src, doco) else f'{doco - src:+.2f}'} |")
    P("\nUji berpasangan per kolom (unit = seed × domain; p Wilcoxon hanya deskriptif, unit sedikit):\n")
    P("| Kolom | Perbandingan | ΔACC | menang | n | p |\n|---|---|---|---|---|---|")
    pt = {}
    for col in per:
        if not ok[col]:
            continue
        for a, b in (("F+K2+DINOv2", "DOCO+DINOv2"), ("F+K2+DINOv2", "DOCO+P1")):
            s = paired(per[col], a, b); pt[f"{col}|{a} - {b}"] = s
            P(f"| {col} | PACE − {b} | {s['dacc']:+.2f} | {s['wins']}/{s['n']} | {s['n']} | {s['p']:.2g} |")
    js = {"machine": T2.MACHINE, "table3": {f"{a}|{j}": v for (a, j), v in cells.items()},
          "table3_std_seed": {f"{a}|{j}": v for (a, j), v in std.items()},
          "table3_per_seed": {f"{a}|{j}": v for (a, j), v in seeds.items()},
          "per_domain": {col: {sd: per[col][sd] for sd in (1, 2, 3)} for col in COLS},
          "gate4": gate4, "sanity_source": sanity, "paired": pt, "missing": sorted(set(MISSING + T2.MISSING))}
    OUT.write_text(json.dumps(js, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
