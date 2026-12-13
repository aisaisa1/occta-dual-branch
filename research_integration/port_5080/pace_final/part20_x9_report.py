"""PART 20 X9 report: A3 re-measured with 1 BLAS/OpenMP/MKL thread (p20_cost_r*_<cfg>) next to the PART 11 A3 numbers, and the
PART 18-format rows (efficiency_runs_blas1.csv) next to TABLE_EFFICIENCY_5080.md. Writes 25_efficiency_rerun/.
  python -B -m research_integration.port_5080.pace_final.part20_x9_report
"""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path

import numpy as np

from research_integration.port_5080.pace_final import part20_k2x as X

OUT = X.MIR / "25_efficiency_rerun"
R = Path(os.environ["VRDD_WORK_ROOT"]) / "DOCO_SM" / "runs"
CFG = {"A0": ("A0", "DOCO+P1"), "VIT_K2": ("PO_LR", "PACE ViT-only (PO_LR+K2)"), "A0_DINO": ("A0", "DOCO+DINOv2"), "PACE": ("PO_LR", "PACE full")}
KEYS = ["harness_runtime_s", "proc_wall_s", "timed_span_s_b1_155", "gpu_compute_s_b1_155", "ms_per_image_gpu", "peak_allocated_gib", "peak_reserved_gib", "alloc_growth_mib", "acc"]


def ms(v):
    v = np.asarray(v, float)
    return float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0


def main():
    rows = []
    for rep in (1, 2, 3):
        for c, (arm, lab) in CFG.items():
            f = R / f"p20_cost_r{rep}_{c}" / "textures" / arm / "01_shot_noise" / "cost.json"
            j = json.loads(f.read_text())
            rows.append({"repeat": rep, "config": c, "system": lab, **{k: j[k] for k in KEYS}})
    X.wcsv(OUT / "cost_online_blas1.csv", rows)
    old = {}
    with open(X.MIR / "13_online/cost_online.csv") as f:
        for r in csv.DictReader(f):
            if r["row"] in ("mean", "std_ddof1"):
                old[(r["row"], r["config"])] = r
    L = ["# X9: efisiensi bersih (1 thread BLAS / OpenMP / MKL untuk semua konfigurasi; amandemen A20-eff)", "",
         "Temuan jalur kode ditulis sebelum pengukuran: `X9_CODEPATH.md`.", "",
         "## A3 ulang (protokol PART 11 A3: Textures domain 01, batch 0 warm-up, 3 ulangan Latin square, proses baru per run)", "",
         "| sistem | peak allocated GiB | peak reserved GiB | GPU compute s (b1-155) | ms/img GPU | wall harness s/domain (1 thread) | wall harness s/domain A3 lama (24 thread) | ACC |",
         "|---|---|---|---|---|---|---|---|"]
    summ = []
    for c, (arm, lab) in CFG.items():
        q = [r for r in rows if r["config"] == c]
        s = {k: ms([r[k] for r in q]) for k in KEYS}
        summ.append({"config": c, "system": lab, **{f"{k}_mean": v[0] for k, v in s.items()}, **{f"{k}_sd": v[1] for k, v in s.items()}})
        o = old.get(("mean", c)); osd = old.get(("std_ddof1", c))
        ow = f"{float(o['harness_runtime_s']):.1f} ± {float(osd['harness_runtime_s']):.1f}" if o else "–"
        L.append(f"| {lab} | {s['peak_allocated_gib'][0]:.3f} ± {s['peak_allocated_gib'][1]:.3f} | {s['peak_reserved_gib'][0]:.3f} ± {s['peak_reserved_gib'][1]:.3f} | "
                 f"{s['gpu_compute_s_b1_155'][0]:.1f} ± {s['gpu_compute_s_b1_155'][1]:.1f} | {s['ms_per_image_gpu'][0]:.2f} | "
                 f"**{s['harness_runtime_s'][0]:.1f} ± {s['harness_runtime_s'][1]:.1f}** | {ow} | {s['acc'][0]:.4f} |")
    X.wcsv(OUT / "cost_online_blas1_summary.csv", summ)
    g = {r["config"]: r for r in summ}
    L += ["", f"A4: pertumbuhan memory_allocated b1→b155 maksimum {max(r['alloc_growth_mib'] for r in rows):.2f} MiB (ambang 64).",
          "ACC per konfigurasi sama di ketiga ulangan (lihat cost_online_blas1.csv).", ""]
    # PART 18-format rows
    f18 = OUT / "efficiency_runs_blas1.csv"
    if f18.is_file():
        E = list(csv.DictReader(open(f18)))
        O = list(csv.DictReader(open(X.MIR / "../BASELINES_18/efficiency_runs.csv")))
        L += ["## Format PART 18 (NVML peak per proses, s/domain 01, rel. Tent pada benchmark yang sama; 1 thread)", "",
              "| baris | benchmark | s/domain 1 thread | rel. Tent 1 thread | s/domain PART 18 (24 thread) | rel. Tent PART 18 | NVML peak MiB 1 thread | NVML peak MiB PART 18 | status |",
              "|---|---|---|---|---|---|---|---|---|"]
        out = []
        for bn in ("imagenet_c", "laion_c"):
            def agg(T, row):
                v = [float(r["s_domain01"]) for r in T if r["row"] == row and r["bench"] == bn and r["status"] == "OK"]
                p = [float(r["nvml_peak_mib"]) for r in T if r["row"] == row and r["bench"] == bn and r["status"] == "OK"]
                return (float(np.mean(v)) if v else None, float(np.std(v, ddof=1)) if len(v) > 1 else 0.0, float(np.mean(p)) if p else None, len(v))
            tn, to = agg(E, "tent")[0], agg(O, "tent")[0]
            for row in ("tent", "DOCO+P1", "PACE w/o DINOv2", "DOCO+DINOv2", "PACE"):
                n_, o_ = agg(E, row), agg(O, row)
                out.append({"row": row, "bench": bn, "s_mean": n_[0], "s_sd": n_[1], "rel_tent": n_[0] / tn if n_[0] and tn else None,
                            "nvml_peak_mib": n_[2], "n_ok": n_[3], "old_s_mean": o_[0], "old_rel_tent": o_[0] / to if o_[0] and to else None, "old_nvml": o_[2]})
                L.append(f"| {row} | {bn} | {n_[0]:.1f} ± {n_[1]:.1f} | {n_[0] / tn:.2f} | {o_[0]:.1f} | {o_[0] / to:.2f} | {n_[2]:.0f} | {o_[2]:.0f} | {n_[3]}/3 OK |")
        X.wcsv(OUT / "efficiency_blas1_summary.csv", out)
        L += ["", "Baris TRIADE (COMPOSED) tidak diukur ulang dan tidak boleh masuk tabel paper sebagai pengukuran. Tabel lama tetap disimpan."]
    (OUT / "TABLE_X9.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
