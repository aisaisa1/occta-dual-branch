"""PART 20 X16 (CPU, descriptive): statistical sensitivity of K2 (PREREG C.9). F (PO_LR) logits, IN-C + LAION-C int 3, seeds 1-3.
(a) Sub-batch moments: K2 EMA updated per sub-batch of 16 or 32 (prompt trajectory fixed by the batch-64 run). This is a
    sensitivity of the calibration statistics, NOT a test of the adaptation batch size.
(b) Source moments from 50 / 100 / 300 source images (nested = first rows of source300_list.csv; random subsets of 50 and 100
    with default_rng(r), r = 0, 1, 2), P1 transform (part20_source300.py). Default PACE uses source_stats_3060.pt.
Arms on ViT-only (F+K2) and PACE full (fusion with DINOv2). Reported: change of dH(K2 vs F) relative to the default.
  python -B -m research_integration.port_5080.pace_final.part20_x16
"""
from __future__ import annotations

import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from research_integration.port_5080.pace_final import part20_k2x as X

OUT = X.MIR / "30_k2_sensitivity"
SRC = Path(os.environ["VRDD_5080_ROOT"]) / "PART20" / "source300_logits.npz"


def src_sets():
    fs = X.feat(np.load(SRC)["vit_p1"])
    S = {"src300": np.arange(300), "src100_nested": np.arange(100), "src50_nested": np.arange(50)}
    for r in (0, 1, 2):
        rng = np.random.default_rng(r)
        S[f"src100_rand{r}"] = np.sort(rng.choice(300, 100, replace=False))
        S[f"src50_rand{r}"] = np.sort(np.random.default_rng(r).choice(300, 50, replace=False))
    return {k: (fs[i].mean(0), fs[i].std(0, ddof=1)) for k, i in S.items()}


def worker(job):
    bn, st, sd = job
    M = src_sets()
    arms = {"default": {}, "sub32": {"sub": 32}, "sub16": {"sub": 16}}
    arms.update({k: {"mu_src": v[0], "sd_src": v[1]} for k, v in M.items()})
    K = {(a, s): X.K2X(**kw) for a, kw in arms.items() for s in ("vit", "pace")}
    Z = {a: X.Fuse() for a in arms}; ZF = X.Fuse()
    rows = []
    for di, k in enumerate(X.keys(bn)):
        d = X.load(bn, st, sd, k, ("L1", "Ld"))
        y = d["y"]; f = X.feat(d["L1"])
        base = {"benchmark": bn, "stream": st, "group": X.group(st), "seed": sd, "domain_index": di, "domain": k[3:]}
        rows.append({**base, "system": "ViT-only", "arm": "F (no K2)", **X.met(X.logsm(d["L1"]), X.lse(d["L1"]), y)})
        c, s = ZF(d["L1"], d["Ld"]); rows.append({**base, "system": "PACE", "arm": "F (no K2)", **X.met(c, s, y)})
        for a in arms:
            Lv = X.to_logit(K[(a, "vit")](f)); rows.append({**base, "system": "ViT-only", "arm": a, **X.met(X.logsm(Lv), X.lse(Lv), y)})
            Lp = X.to_logit(K[(a, "pace")](f)); c, s = Z[a](Lp, d["Ld"]); rows.append({**base, "system": "PACE", "arm": a, **X.met(c, s, y)})
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [(bn, st, sd) for bn in ("imagenet_c", "laion_c") for st in X.ST for sd in (1, 2, 3)]
    rows = []
    with ProcessPoolExecutor(8) as ex:
        for rr in ex.map(worker, jobs):
            rows += rr
    X.wcsv(OUT / "X16_per_domain.csv", rows)
    U = {}
    for r in rows:
        U.setdefault((r["benchmark"], r["system"], r["arm"], r["stream"], r["seed"]), []).append(r)
    arms = sorted({r["arm"] for r in rows} - {"F (no K2)", "default"}, key=lambda a: (not a.startswith("sub"), a))
    summ, res = [], {"commit": X.git_head()}
    L = ["# X16: sensitivitas statistik K2 (deskriptif)", "",
         "Sub-batch = sensitivitas statistik kalibrasi (trajectory prompt tetap dari batch 64), bukan uji batch size adaptasi.",
         "Sumber: momen dari 50/100/300 gambar `source300_list.csv` (transform P1); default PACE = `source_stats_3060.pt`.", ""]
    for bn in ("imagenet_c", "laion_c"):
        conf = X.CONF[bn]
        for sysn in ("ViT-only", "PACE"):
            L += [f"## {bn} — {sysn}", "", "| arm | ACC | AUROC | H | ΔH K2 vs F | perubahan ΔH vs default [CI] menang |", "|---|---|---|---|---|---|"]
            um = lambda a, m: {(s, sd): np.mean([q[m] for q in U[(bn, sysn, a, s, sd)]]) for s in conf for sd in (1, 2, 3)}  # noqa: E731
            F = um("F (no K2)", "h"); D = um("default", "h")
            for a in ["F (no K2)", "default"] + arms:
                rec = {"benchmark": bn, "system": sysn, "arm": a}
                for m in ("acc", "auroc", "h"):
                    rec[m] = float(np.mean(list(um(a, m).values())))
                A = um(a, "h"); rec["dH_vs_F"] = float(np.mean([A[u] - F[u] for u in A]))
                cell = "–"
                if a not in ("F (no K2)", "default"):
                    cl = {}
                    for (s, sd), v in A.items():
                        cl.setdefault(s, []).append(v - D[(s, sd)])
                    b = X.boot(cl); rec.update({"change_vs_default": b["mean"], "lo": b["ci_lo"], "hi": b["ci_hi"], "wins": b["wins"]})
                    cell = f"{X.fmt(b, 3)} {b['wins']}/{b['n_units']}"
                summ.append(rec)
                L.append(f"| {a} | {rec['acc']:.2f} | {rec['auroc']:.2f} | {rec['h']:.2f} | {rec['dH_vs_F']:+.2f} | {cell} |")
            L.append("")
    X16 = {f"{r['benchmark']}|{r['system']}|{r['arm']}": r.get("change_vs_default") for r in summ if r["arm"] in ("sub16", "src50_nested")}
    res["X16-R1"] = X16
    X.wcsv(OUT / "X16_summary.csv", summ)
    (OUT / "X16_rules.json").write_text(json.dumps(res, indent=1))
    L.append("X16-R1 (deskriptif): perubahan ΔH pada sub-batch 16 dan sumber 50 gambar (nested): " + "; ".join(f"{k} {v:+.3f}" for k, v in X16.items()))
    (OUT / "TABLE_X16.md").write_text("\n".join(L) + "\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
