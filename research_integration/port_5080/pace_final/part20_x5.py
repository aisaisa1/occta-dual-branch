"""PART 20 X5 (CPU): strongest baselines with the P1 input normalisation, seed 1. Arms: N (native), N+P1, N+P1+K2; scores
native (-entropy) and energy. K2 = posthoc.K2G with the P1 source moments of k2_plugin/source_moments.py (mu_P1, sd_P1), state
continual per stream. Gates per method (PART 10 definitions): G-head (source head, unchanged over the run), G-lin (>= 99.9 % of
samples with relative residual < 1e-4, every stream, first and last domain), G-score, native metric recompute, and identical
sample ids between N and N+P1. CI = cluster bootstrap over streams of the stream-mean differences.
  python -B -m research_integration.port_5080.pace_final.part20_ck x5
"""
from __future__ import annotations

import csv
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from research_integration.port_5080.pace_final import part20_k2x as X
from research_integration.port_5080.pace_final import posthoc as PH
from research_integration.port_5080.k2_plugin.analyze import head_sha, metr, neg_ent

lse = X.lse
R = Path(os.environ["VRDD_5080_ROOT"])
OUT = X.MIR / "21_baselines_p1"
P1R = R / "PART20/X5/runs_p1"
NAT = {"eataunient": R / "K2_PLUGIN/runs", "ostta": R / "K2_PLUGIN/runs", "dpcore": R / "BASELINES_18/runs"}
PST = {"places365": "places365", "textures": "textures", "inaturalist": "inaturalist", "sun": "sun", "ssb_hard": "ssb-hard", "ninco": "ninco_ood_classes"}
LAB = {"eataunient": "UniEnt (EATA-UniEnt)", "dpcore": "DPCore", "ostta": "OSTTA"}
BN = ("imagenet_c", "laion_c")
HEAD = head_sha()  # before the fork: FK.HW is one open npz handle, concurrent reads from forked workers corrupt each other


def glin(L):
    r = L.astype(np.float64) - X.B
    return np.linalg.norm(r - r @ X.PINV.T @ X.W.T, axis=1) / np.linalg.norm(r, axis=1)


def worker(job):
    m, bn, st = job
    sm = np.load(R / "K2_PLUGIN/source_moments.npz")
    dn, dp = NAT[m] / bn / m / "s1" / PST[st], P1R / bn / m / "s1" / PST[st]
    S = json.loads((dp / "STREAM.json").read_text())
    g = {"head_source": all(h == HEAD for h in S["head_start"].values()), "head_unchanged": S["head_unchanged"], "lin_frac": 1.0,
         "score": 0.0, "recompute": 0.0, "same_samples": True}
    PH.MU_SRC, PH.SD_SRC = sm["mu_P1"], sm["sd_P1"]
    K = PH.K2G(); rows = []
    keys = X.keys(bn)
    for i, k in enumerate(keys):
        zn, zp = np.load(dn / f"{k}.npz"), np.load(dp / f"{k}.npz")
        jn, jp = (json.loads((d / f"{k}.json").read_text()) for d in (dn, dp))
        g["same_samples"] &= jn["sample_id_sha256"] == jp["sample_id_sha256"] and bool(np.array_equal(zn["labels"], zp["labels"]))
        y = zp["labels"]; L = zp["logits"]
        if i in (0, len(keys) - 1):
            g["lin_frac"] = min(g["lin_frac"], float((glin(L) < 1e-4).mean()))
        g["score"] = max(g["score"], float(np.abs(neg_ent(L) - zp["score_native"]).max()))
        base = {"method": m, "benchmark": bn, "stream": st, "group": X.group(st), "seed": 1, "domain_index": i, "domain": k[3:]}
        V = PH.to_logit(K(PH.feat(L)))
        for arm, A, s in (("N", zn["logits"], zn["score_native"]), ("N+P1", L, zp["score_native"]), ("N+P1+K2", V, neg_ent(V))):
            for sc, v in (("native", s), ("energy", lse(A))):
                a = metr(A.argmax(1), v, y); rows.append({**base, "arm": arm, "score": sc, "acc": a[0], "auroc": a[1], "h": a[2]})
                if arm != "N+P1+K2":
                    j = (jn if arm == "N" else jp)["metrics"]
                    g["recompute"] = max(g["recompute"], abs(a[1] / 100 - j["auc_ent" if sc == "native" else "auc_energy"]), abs(a[0] / 100 - j["acc"]))
    wall = json.loads((dp / "launch.json").read_text())["wall_s"]
    return rows, {"method": m, "benchmark": bn, "stream": st, **g, "wall_s": wall}


def main():
    jobs = [(m, bn, st) for bn in BN for m in LAB for st in X.ST]
    rows, gates = [], []
    with ProcessPoolExecutor(8) as ex:
        for rr, g in ex.map(worker, jobs):
            rows += rr; gates.append(g)
    X.wcsv(OUT / "X5_per_domain.csv", rows); X.wcsv(OUT / "X5_gates.csv", gates)
    ok = {m: all(g["head_source"] and g["head_unchanged"] and g["lin_frac"] >= 0.999 and g["score"] <= 1e-4 and g["recompute"] <= 1e-6 and g["same_samples"]
                 for g in gates if g["method"] == m) for m in LAB}
    U = {}
    for r in rows:
        for q in ("acc", "auroc", "h"):
            U.setdefault((r["benchmark"], r["method"], r["arm"], r["score"], q), {}).setdefault(r["stream"], []).append(r[q])
    U = {k: {s: float(np.mean(v)) for s, v in d.items()} for k, d in U.items()}
    P = {}
    with open(X.MIR / "01_main/main_results_per_domain.csv") as f:
        for r in csv.DictReader(f):
            if r["arm"] in ("M2", "M5") and r["benchmark"] in BN:
                for q, c in (("acc", "ACC"), ("auroc", "AUROC"), ("h", "H")):
                    P.setdefault((r["benchmark"], r["arm"], q), {}).setdefault((r["ood"], int(r["seed"])), []).append(float(r[c]))
    P = {k: {u: float(np.mean(v)) for u, v in d.items()} for k, d in P.items()}
    res, summ = {"commit": X.git_head(), "gates_pass": ok, "gpu_hours": sum(g["wall_s"] for g in gates) / 3600}, []
    T = ["# X5: baseline terkuat dengan normalisasi input P1 (seed 1)", "",
         "N = native (tanpa P1); N+P1 = satu-satunya perubahan `Normalize(0.5, 0.5)`; N+P1+K2 = K2 plug-in dengan momen sumber P1. Deskriptif (X5-R1).",
         "CI = cluster bootstrap atas stream (IN-C 5 stream konfirmatori, LAION-C 6). PACE = rata-rata 3 seed; ΔH PACE dipasangkan pada seed 1.",
         "Baseline di sini ViT saja; PACE penuh juga memakai DINOv2, jadi baris F+K2 (ViT saja) adalah pembanding dengan encoder setara.", "",
         f"36/36 stream COMPLETE, 0 FAILED, 0 BLOCKED. GPU aktual {res['gpu_hours']:.2f} jam (stream selesai; tidak termasuk gate dan 2 stream terpotong reboot).", "",
         "Titik injeksi P1 dan statistik sumber: UniEnt, citra Fisher dihitung ulang dengan P1 lewat jalur native; DPCore, statistik sumber native sudah memakai Normalize(0.5, 0.5), tidak berubah; OSTTA tidak memakai citra sumber.", "",
         "| gate | " + " | ".join(LAB.values()) + " |", "|---|---|---|---|",
         "| head sumber dan tidak berubah, G-lin, skor = −entropi, recompute metrik, sampel identik dengan native | " + " | ".join("PASS" if ok[m] else "**FAIL**" for m in LAB) + " |", ""]
    allbest = {}
    for bn in BN:
        for g in ("all", "near", "far"):
            sts = [s for s in X.CONF[bn] if g == "all" or X.group(s) == g]
            mean = lambda d: float(np.mean([d[s] for s in sts]))
            pm = {a: {q: float(np.mean([v for (s, _), v in P[(bn, a, q)].items() if s in sts])) for q in ("acc", "auroc", "h")} for a in ("M2", "M5")}
            T += [f"## {bn} — {g} ({len(sts)} stream)", "", "| metode | arm | skor | ACC | AUROC | H | ΔH vs N [CI] menang | PACE − arm ΔH [CI] menang | F+K2 − arm ΔH [CI] menang |", "|---|---|---|---|---|---|---|---|---|"]
            for m in LAB:
                for arm in ("N", "N+P1", "N+P1+K2"):
                    if arm == "N+P1+K2" and not ok[m]:
                        T.append(f"| {LAB[m]} | {arm} | – | BLOCKED (gate) | | | | | |"); continue
                    for sc in ("native", "energy"):
                        v = {q: U[(bn, m, arm, sc, q)] for q in ("acc", "auroc", "h")}
                        rec = {"benchmark": bn, "group": g, "method": m, "arm": arm, "score": sc, **{q: mean(v[q]) for q in v}}
                        cell = "–"
                        if arm != "N":
                            b = X.boot({s: [v["h"][s] - U[(bn, m, "N", sc, "h")][s]] for s in sts}); cell = f"{X.fmt(b)} {b['wins']}/{b['n_units']}"
                            rec.update({f"dH_vs_N_{k}": b[k] for k in ("mean", "ci_lo", "ci_hi", "p", "wins")})
                            for q in ("acc", "auroc"):
                                bq = X.boot({s: [v[q][s] - U[(bn, m, "N", sc, q)][s]] for s in sts}); rec.update({f"d{q}_vs_N_{k}": bq[k] for k in ("mean", "ci_lo", "ci_hi")})
                        cc = []
                        for a, nm in (("M5", "PACE"), ("M2", "FK2")):
                            b = X.boot({s: [P[(bn, a, "h")][(s, 1)] - v["h"][s]] for s in sts}); cc.append(f"{X.fmt(b)} {b['wins']}/{b['n_units']}")
                            rec.update({f"{nm}_minus_arm_dH_{k}": b[k] for k in ("mean", "ci_lo", "ci_hi", "p", "wins")})
                        summ.append(rec)
                        T.append(f"| {LAB[m]} | {arm} | {sc} | {rec['acc']:.2f} | {rec['auroc']:.2f} | {rec['h']:.2f} | {cell} | {cc[0]} | {cc[1]} |")
            T += [f"| F+K2 (ViT saja, 3 seed) | – | energy | {pm['M2']['acc']:.2f} | {pm['M2']['auroc']:.2f} | {pm['M2']['h']:.2f} | – | – | – |",
                  f"| **PACE** (3 seed) | – | fusi | {pm['M5']['acc']:.2f} | {pm['M5']['auroc']:.2f} | {pm['M5']['h']:.2f} | – | – | – |", ""]
            if g == "all":
                best = max((r for r in summ if r["benchmark"] == bn and r["group"] == "all"), key=lambda r: r["h"])
                allbest[bn] = {"best_baseline": f"{best['method']} {best['arm']} {best['score']}", "best_h": best["h"], "PACE_h": pm["M5"]["h"], "FK2_h": pm["M2"]["h"],
                               "PACE_highest": pm["M5"]["h"] > best["h"], "FK2_highest": pm["M2"]["h"] > best["h"]}
    res["X5-R1"] = allbest
    T += ["## X5-R1 (deskriptif)", ""]
    for bn, b in allbest.items():
        T.append(f"- {bn}: baseline terbaik = {b['best_baseline']} (H {b['best_h']:.2f}); PACE {b['PACE_h']:.2f} → {'tetap tertinggi' if b['PACE_highest'] else '**bukan tertinggi**'}; F+K2 ViT saja {b['FK2_h']:.2f} → {'tertinggi' if b['FK2_highest'] else '**bukan tertinggi**'}.")
    X.wcsv(OUT / "X5_summary.csv", summ)
    (OUT / "X5_rules.json").write_text(json.dumps(res, indent=1, default=lambda o: o.item()))
    (OUT / "TABLE_BASELINES_P1.md").write_text("\n".join(T) + "\n")
    print(json.dumps(res, indent=1, default=lambda o: o.item()))


if __name__ == "__main__":
    main()
