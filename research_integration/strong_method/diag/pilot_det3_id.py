"""DET3 identification (PILOT_DET3_ID.md, frozen): three-source detection score for TRIADE. CPU, 3060 stored logits.
  python -B -m research_integration.strong_method.diag.pilot_det3_id dev   > logs/pilot_det3_dev.md
  python -B -m research_integration.strong_method.diag.pilot_det3_id laion > logs/pilot_det3_laion.md   (only if dev GO)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon
from sklearn.metrics import roc_auc_score

from research_integration.dual_backbone.final_system import RunningZ, hm, logsm, lse
from research_integration.strong_method.diag import final_tables_k2 as FK

REPO = Path(__file__).resolve().parents[3]
RUNS = Path("E:/DOCO_SM/runs")
DROOT = Path("E:/DOCO_DB_3060/dinov2_l14_lc")
ST = ["places365", "textures", "inaturalist", "sun", "ssb_hard", "ninco"]
CORR = ["gaussian_noise", "shot_noise", "impulse_noise", "defocus_blur", "glass_blur", "motion_blur", "zoom_blur", "snow",
        "frost", "fog", "brightness", "contrast", "elastic_transform", "pixelate", "jpeg_compression"]
BENCH = {"dev": ("imagenet_c", {1: "main", 2: "seed2", 3: "seed3"}, [f"{i:02d}_{c}" for i, c in enumerate(CORR)]),
         "laion": ("laion_c", {1: "L_main", 2: "seed2_laion", 3: "seed3_laion"},
                   ["00_mosaic", "01_vertical_lines", "02_glitched", "03_luminance", "04_geometric_shapes", "05_sticker"])}
ARMS = {"T2": ("A", "D"), "P2": ("V", "D"), "DET3": ("V", "A", "D"), "VA": ("V", "A")}


def run(stage):
    bench, tags, keys = BENCH[stage]
    res = {a: {} for a in ARMS}   # arm -> (st,k) -> [(acc, auc, h)]
    cor = {"V-A": [], "V-D": [], "A-D": []}
    for st in ST:
        for sd in (1, 2, 3):
            kV, kA = FK.K2(), FK.K2()
            Z = {a: {s: RunningZ() for s in src} for a, src in ARMS.items()}
            for k in keys:
                zl = np.load(RUNS / tags[sd] / st / "PO_LR" / k / "outputs.npz")
                za = np.load(RUNS / tags[sd] / st / "PO_LR_ALL" / k / "outputs.npz")
                dz = np.load(DROOT / bench / st / f"{k}.npz")
                y = zl["labels"]
                assert np.array_equal(za["labels"], y) and np.array_equal(dz["labels"], y), (st, sd, k)
                V, A, Ld = kV(zl["logits"]), kA(za["logits"]), dz["logits"]
                E = {"V": lse(V), "A": lse(A), "D": lse(Ld)}
                kn = y >= 0
                acc = float((((logsm(V) + logsm(Ld)) / 2).argmax(1)[kn] == y[kn]).mean())
                zs = {}
                for a, src in ARMS.items():
                    zz = {s: Z[a][s](E[s]) for s in src}
                    if a == "DET3":
                        zs = zz
                    auc = float(roc_auc_score(kn, sum(zz.values())))
                    res[a].setdefault((st, k), []).append((100 * acc, 100 * auc, 100 * hm(acc, auc)))
                for p, (u, v) in (("V-A", ("V", "A")), ("V-D", ("V", "D")), ("A-D", ("A", "D"))):
                    cor[p].append(float(np.corrcoef(zs[u], zs[v])[0, 1]))
            print(f"{st} s{sd} done", file=sys.stderr, flush=True)
    return res, cor


def report(stage, res, cor):
    P = print
    U = {a: np.array([np.mean(v, 0) for _, v in sorted(res[a].items())]) for a in ARMS}
    n = len(U["T2"])
    P(f"# DET3 identification (PILOT_DET3_ID.md), RTX 3060, {BENCH[stage][0]}, seeds 1-3, ratio 0.50\n")
    P(f"Unit = (stream, domain), seed mean, {n} units. Class = TRIADE fusion in every arm (ACC identical).\n")
    P("| Arm | score | ACC | AUROC | H |"); P("|---|---|---|---|---|")
    for a, src in ARMS.items():
        m = U[a].mean(0)
        P(f"| {a} | {' + '.join('Z(' + s + ')' for s in src)} | {m[0]:.2f} | {m[1]:.2f} | {m[2]:.2f} |")
    P("\n| Contrast | dAUROC | dH | wins | Wilcoxon p |"); P("|---|---|---|---|---|")
    out = {}
    for x, z in (("DET3", "T2"), ("DET3", "P2"), ("P2", "T2"), ("VA", "T2")):
        d = U[x][:, 2] - U[z][:, 2]; du = U[x][:, 1] - U[z][:, 1]
        p = wilcoxon(d)[1] if np.any(d != 0) else 1.0
        out[f"{x}-{z}"] = (float(d.mean()), int((d > 0).sum()))
        P(f"| {x} - {z} | {du.mean():+.2f} | {d.mean():+.2f} | {int((d > 0).sum())}/{n} | {p:.1e} |")
    P("\n### DET3 - T2 per stream\n"); P("| Stream | dAUROC | dH |"); P("|---|---|---|")
    ks = sorted(res["T2"])
    for st in ST:
        ix = [i for i, u in enumerate(ks) if u[0] == st]
        P(f"| {st} | {(U['DET3'][ix, 1] - U['T2'][ix, 1]).mean():+.2f} | {(U['DET3'][ix, 2] - U['T2'][ix, 2]).mean():+.2f} |")
    P("\nMean per-domain correlation of the z-scored energies: " +
      ", ".join(f"{p} {np.mean(v):.3f}" for p, v in cor.items()) + "\n")
    d, w = out["DET3-T2"]
    if stage == "dev":
        v = "GO" if (d >= 0.30 and w >= 60) else "NO-GO"
        P(f"## Verdict (dev)\nDET3 - T2 {d:+.2f} H ({w}/{n}); criterion >= +0.30 with >= 60/90 -> **{v}**")
    else:
        v = "CONFIRMED" if (d > 0 and w >= 20) else "NOT CONFIRMED"
        P(f"## Verdict (LAION confirmation)\nDET3 - T2 {d:+.2f} H ({w}/{n}); criterion > 0 with >= 20/36 -> **{v}**")
    with open(REPO / f"research_integration/strong_method/logs/pilot_det3_{stage}.json", "w", encoding="utf-8",
              newline="\n") as fh:
        fh.write(json.dumps({"means": {a: U[a].mean(0).tolist() for a in ARMS}, "contrasts": out,
                             "corr": {p: float(np.mean(v)) for p, v in cor.items()}, "verdict": v}, indent=1))


if __name__ == "__main__":
    stg = sys.argv[1]
    assert stg in BENCH
    report(stg, *run(stg))
