"""PART 20 X2 (CPU): P1 (all-target) - P2 (routed-known, DOCO routing mask of PO_LR) per mode affine / mean / std, for
ViT-only (F+K2) and PACE full (F+K2+DINOv2, tables_part2 fusion). Descriptive (X2-R1). Also E11 C0-C4 per OOD stream with
a 3-seed interval (from the frozen _posthoc outputs, seed-level t interval, n = 3).
  python -B -m research_integration.port_5080.pace_final.part20_x2 [--jobs 8]
"""
from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.stats import t as tdist

from research_integration.port_5080.pace_final import part20_k2x as X

OUT = X.MIR / "20_part20"
MODES = ("affine", "mean", "std")


def worker(job):
    bn, st, sd = job
    K = {(m, p, s): X.K2X(mode=m) for m in MODES for p in ("P1", "P2") for s in ("vit", "pace")}
    Fz = {(m, p): X.Fuse() for m in MODES for p in ("P1", "P2")}
    rows = []
    for di, k in enumerate(X.keys(bn)):
        d = X.load(bn, st, sd, k, ("L1", "Ld"))
        y = d["y"]; nb = len(y) // 64; f = X.feat(d["L1"]); u1 = list(d["used1"].reshape(nb, 64))
        for m in MODES:
            for p in ("P1", "P2"):
                msk = None if p == "P1" else u1
                Lv = X.to_logit(K[(m, p, "vit")](f, msk, msk))
                Lp = X.to_logit(K[(m, p, "pace")](f, msk, msk))
                c, s = Fz[(m, p)](Lp, d["Ld"])
                for sysn, (cc, ss) in (("ViT-only", (X.logsm(Lv), X.lse(Lv))), ("PACE", (c, s))):
                    rows.append({"benchmark": bn, "stream": st, "group": X.group(st), "seed": sd, "domain_index": di, "domain": k[3:],
                                 "mode": m, "pop": p, "system": sysn, **X.met(cc, ss, y)})
    return rows


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args()
    jobs = [(bn, st, sd) for bn in ("imagenet_c", "laion_c") for st in X.ST for sd in (1, 2, 3)]
    rows = []
    with ProcessPoolExecutor(a.jobs) as ex:
        for rr in ex.map(worker, jobs):
            rows += rr
    X.wcsv(OUT / "X2_per_domain.csv", rows)
    U = {}
    for r in rows:
        U.setdefault((r["benchmark"], r["stream"], r["group"], r["seed"], r["mode"], r["system"], r["pop"]), []).append(r)
    out = []
    L = ["# X2: dekomposisi P1 (all-target) − P2 (routed-known)", "",
         "Deskriptif (X2-R1). Unit = stream × seed; CI = cluster bootstrap atas stream (IN-C 5 stream konfirmatori, LAION 6).", ""]
    for bn in ("imagenet_c", "laion_c"):
        conf = X.CONF[bn]
        for g, sts in (("all", conf), ("near", [s for s in conf if s in X.NEAR]), ("far", [s for s in conf if s in X.FAR])):
            L += [f"## {bn} — {g}", "", "| sistem | mode | P1 ACC/AUROC/H | P2 ACC/AUROC/H | ΔACC [CI] menang | ΔAUROC [CI] menang | ΔH [CI] menang |",
                  "|---|---|---|---|---|---|---|"]
            for sysn in ("ViT-only", "PACE"):
                for m in MODES:
                    rec = {"benchmark": bn, "group": g, "system": sysn, "mode": m}
                    cells = {}
                    for met_ in ("acc", "auroc", "h"):
                        cl = {}; v1 = []; v2 = []
                        for s in sts:
                            for sd in (1, 2, 3):
                                a1 = np.mean([q[met_] for q in U[(bn, s, X.group(s), sd, m, sysn, "P1")]])
                                a2 = np.mean([q[met_] for q in U[(bn, s, X.group(s), sd, m, sysn, "P2")]])
                                cl.setdefault(s, []).append(a1 - a2); v1.append(a1); v2.append(a2)
                        b = X.boot(cl)
                        rec.update({f"P1_{met_}": float(np.mean(v1)), f"P2_{met_}": float(np.mean(v2)), f"d{met_}": b["mean"],
                                    f"d{met_}_lo": b["ci_lo"], f"d{met_}_hi": b["ci_hi"], f"d{met_}_p": b["p"], f"d{met_}_wins": b["wins"], "n_units": b["n_units"]})
                        cells[met_] = b
                    out.append(rec)
                    L.append(f"| {sysn} | {m} | {rec['P1_acc']:.2f}/{rec['P1_auroc']:.2f}/{rec['P1_h']:.2f} | {rec['P2_acc']:.2f}/{rec['P2_auroc']:.2f}/{rec['P2_h']:.2f} | "
                             + " | ".join(f"{X.fmt(cells[x])} {cells[x]['wins']}/{cells[x]['n_units']}" for x in ("acc", "auroc", "h")) + " |")
            L.append("")
    X.wcsv(OUT / "X2_decomposition.csv", out)
    # ---- E11 C0-C4 per OOD with a 3-seed interval (frozen posthoc outputs)
    ph = Path(os.environ["VRDD_5080_ROOT"]) / "PACE_FINAL_EXPERIMENTS" / "_posthoc"
    E = {}
    for fj in ph.glob("*.json"):
        for r in json.loads(fj.read_text())["rows"]:
            if r["experiment"] == "E11" and r["arm"] in ("C0", "C1", "C2", "C3", "C4"):
                E.setdefault((r["benchmark"], r["stream"], r["arm"], r["seed"]), []).append(r)
    e11 = []
    L += ["## E11 C0–C4 per OOD (rata-rata 3 seed ± interval t 95 %, n = 3; deskriptif)", "",
          "C0 = F, C1 = mean-only, C2 = std-only, C3 = tanpa EMA (ρ 0), C4 = K2 default (affine).", "",
          "| benchmark | stream | arm | ACC | AUROC | H |", "|---|---|---|---|---|---|"]
    tq = tdist.ppf(0.975, 2)
    for bn in ("imagenet_c", "laion_c"):
        for st in X.ST:
            for arm in ("C0", "C1", "C2", "C3", "C4"):
                rec = {"benchmark": bn, "stream": st, "arm": arm}; cell = []
                for met_ in ("acc", "auroc", "h"):
                    v = np.array([np.mean([q[met_] for q in E[(bn, st, arm, sd)]]) for sd in (1, 2, 3)])
                    hw = float(tq * v.std(ddof=1) / np.sqrt(3))
                    rec[met_], rec[f"{met_}_hw95"] = float(v.mean()), hw
                    cell.append(f"{v.mean():.2f} ± {hw:.2f}")
                e11.append(rec)
                L.append(f"| {bn} | {st} | {arm} | " + " | ".join(cell) + " |")
    X.wcsv(OUT / "X2_E11_per_ood_ci.csv", e11)
    (OUT / "X2_TABLE.md").write_text("\n".join(L) + "\n")
    print("X2 done")


if __name__ == "__main__":
    main()
