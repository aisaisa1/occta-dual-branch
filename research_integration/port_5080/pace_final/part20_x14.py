"""PART 20 X14 (CPU, exploratory): K2 on the frozen DINOv2-L lc logits (M3). Feature reconstruction f = (L - b) W_D+^T with
the official linear head of dinov2_vitl14_lc; source moments (mean, std ddof 1) from the 300 source images of
source300_list.csv through DINOv2 with its official transform (part20_source300.py). K2 all-target, rho 0.9, eps 1e-6,
batch 64, affine; state continual over the domains of a stream. DINOv2 is frozen and the sample order is seed independent,
so M3 and M3+K2 are identical for seeds 1-3 (unit = stream; seeds copied as for M0).
Gate G-lin (PART 10): relative residual ||W_D h + b - L|| / ||L|| <= 1e-4 on the source images (true head input h) and the
reconstruction residual on every target domain; failure = BLOCKED.
  python -B -m research_integration.port_5080.pace_final.part20_x14
"""
from __future__ import annotations

import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from research_integration.port_5080.pace_final import part20_k2x as X

OUT = X.MIR / "28_k2_second_backbone"
SRC = Path(os.environ["VRDD_5080_ROOT"]) / "PART20" / "source300_logits.npz"


def worker(job):
    bn, st = job
    z = np.load(SRC); WD, bD = z["WD"], z["bD"]; P = np.linalg.pinv(WD)
    fs = (z["dino"].astype(np.float64) - bD) @ P.T
    K = X.K2X(mu_src=fs.mean(0), sd_src=fs.std(0, ddof=1))
    rows, lin = [], 0.0
    for di, k in enumerate(X.keys(bn)):
        zd = np.load(X.BENCH[bn]["dino"] / st / f"{k}.npz"); Ld = zd["logits"].astype(np.float64); y = zd["labels"]
        f = (Ld - bD) @ P.T
        lin = max(lin, float(np.max(np.linalg.norm(f @ WD.T + bD - Ld, axis=1) / np.linalg.norm(Ld, axis=1))))
        Lk = K(f) @ WD.T + bD
        base = {"benchmark": bn, "stream": st, "group": X.group(st), "domain_index": di, "domain": k[3:]}
        rows.append({**base, "arm": "M3", **X.met(X.logsm(Ld), X.lse(Ld), y)})
        rows.append({**base, "arm": "M3+K2", **X.met(X.logsm(Lk), X.lse(Lk), y)})
    return rows, lin


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rep = json.loads((OUT / "source300_report.json").read_text())
    res = {"source": rep, "commit": X.git_head()}
    if not (rep["G_lin_source_rel_max"] <= 1e-4):
        res["status"] = "BLOCKED: G-lin failed on source images"
        (OUT / "X14_rules.json").write_text(json.dumps(res, indent=1)); print(res); return
    jobs = [(bn, st) for bn in ("imagenet_c", "laion_c") for st in X.ST]
    rows, lins = [], {}
    with ProcessPoolExecutor(8) as ex:
        for (rr, ln), j in zip(ex.map(worker, jobs), jobs):
            rows += rr; lins[f"{j[0]}|{j[1]}"] = ln
    res["G_lin_target_reconstruction_rel_max"] = max(lins.values())
    X.wcsv(OUT / "X14_per_domain.csv", rows)
    U = {}
    for r in rows:
        U.setdefault((r["benchmark"], r["arm"], r["stream"]), []).append(r)
    L = ["# X14: K2 pada backbone kedua (DINOv2-L lc frozen, M3) — eksploratif", "",
         f"G-lin sumber: max rel {rep['G_lin_source_rel_max']:.2e} (head {rep['dino_head_shape']}, rank {rep['dino_head_rank']}); "
         f"rekonstruksi target max rel {res['G_lin_target_reconstruction_rel_max']:.2e}.",
         "Catatan: head DINOv2 lc berdimensi masuk 5120 > 1000 kelas, jadi f = W⁺(L − b) adalah proyeksi fitur ke ruang baris head (bukan fitur asli).",
         "M3 tidak bergantung seed (frozen, urutan sampel sama untuk seed 1–3): unit = stream; CI cluster bootstrap atas stream.", ""]
    summ = []
    for bn in ("imagenet_c", "laion_c"):
        conf = X.CONF[bn]
        L += [f"## {bn}", "", "| kelompok | M3 ACC/AUROC/H | M3+K2 ACC/AUROC/H | ΔACC [CI] | ΔAUROC [CI] menang | ΔH [CI] menang |", "|---|---|---|---|---|---|"]
        for g, sts in (("all", conf), ("near", [s for s in conf if s in X.NEAR]), ("far", [s for s in conf if s in X.FAR])):
            rec = {"benchmark": bn, "group": g}
            cells = {}
            for m in ("acc", "auroc", "h"):
                a0 = {s: np.mean([q[m] for q in U[(bn, "M3", s)]]) for s in sts}; a1 = {s: np.mean([q[m] for q in U[(bn, "M3+K2", s)]]) for s in sts}
                b = X.boot({s: [a1[s] - a0[s]] for s in sts})
                rec.update({f"M3_{m}": float(np.mean(list(a0.values()))), f"M3K2_{m}": float(np.mean(list(a1.values()))), f"d{m}": b["mean"],
                            f"d{m}_lo": b["ci_lo"], f"d{m}_hi": b["ci_hi"], f"d{m}_wins": b["wins"], "n_units": b["n_units"]})
                cells[m] = b
            summ.append(rec)
            L.append(f"| {g} | {rec['M3_acc']:.2f}/{rec['M3_auroc']:.2f}/{rec['M3_h']:.2f} | {rec['M3K2_acc']:.2f}/{rec['M3K2_auroc']:.2f}/{rec['M3K2_h']:.2f} | "
                     f"{X.fmt(cells['acc'])} | {X.fmt(cells['auroc'])} {cells['auroc']['wins']}/{cells['auroc']['n_units']} | {X.fmt(cells['h'])} {cells['h']['wins']}/{cells['h']['n_units']} |")
            if g == "all":
                res[f"X14-R1|{bn}"] = {**cells["auroc"], "pass_exploratory": cells["auroc"]["ci_lo"] > 0}
        L.append("")
    L.append(f"X14-R1 (eksploratif, IN-C): ΔAUROC {X.fmt(res['X14-R1|imagenet_c'])} → {'CI bawah > 0' if res['X14-R1|imagenet_c']['pass_exploratory'] else 'CI bawah ≤ 0'}.")
    X.wcsv(OUT / "X14_summary.csv", summ)
    (OUT / "X14_rules.json").write_text(json.dumps(res, indent=1))
    (OUT / "TABLE_X14.md").write_text("\n".join(L) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k != "source"}, indent=1))


if __name__ == "__main__":
    main()
