"""PART 18 (A18) section 4 report (CPU): native comparator tables, efficiency table, figures, paired statistics.

Inputs
  accuracy  : $K2P_ROOT/runs/<bench>/<m>/s1/<stream>/NN_<domain>.{npz,json} (PART 18 runs) and, for ostta / eataunient / doco,
              the PART 10 runs under $VRDD_5080_ROOT/K2_PLUGIN/runs (reused, not re-run). Metrics recomputed from the npz:
              ACC = argmax(logits) on known samples; AUROC native = score the evaluator received (score_native, higher = known);
              AUROC energy = logsumexp(logits); H = harmonic mean(ACC, AUROC). Gate: recomputed ACC and AUROC-energy equal the
              native evaluator's logged acc / auc_energy (json) to 1e-6, else the domain is flagged.
  ours      : seed 1 per domain from tables_part2.stream_seed (the code that produced TABLES_PART2_5080; same inputs), and the
              3-seed means COPIED from TABLES_PART2_5080.json (marked). PACE = F+K2+DINOv2, PACE w/o DINOv2 = F+K2.
  efficiency: BASELINES_18/efficiency_runs.csv (baselines18/eff_launch.py).
Outputs in BASELINES_18/: baselines_per_domain.csv, TABLE_BASELINES_5080.md/.tex, TABLE_EFFICIENCY_5080.md/.tex,
  efficiency_summary.csv, paired18.csv, fig18_F1_<metric>.pdf/png, fig18_F2_<metric>.pdf/png, fig18_F3_breakdown.pdf/png,
  MANIFEST18.json. Missing cells are shown as 'pending' / 'BLOCKED'.
  python -B research_integration/port_5080/baselines18/report18.py
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from research_integration.port_5080.pace_final.analysis import boot  # noqa: E402

HERE = REPO / "research_integration/port_5080"
OUT = HERE / "BASELINES_18"
B5080 = Path(os.environ["VRDD_5080_ROOT"])
RUNS18 = Path(os.environ.get("K2P_ROOT", str(B5080 / "BASELINES_18"))) / "runs"
RUNS10 = B5080 / "K2_PLUGIN" / "runs"
REUSED = {"ostta", "eataunient", "doco"}
NATIVE = ["source", "tent", "eata", "eatacome", "sar", "sarcome", "ostta", "eataunient", "stamp", "dpcore", "cotta", "vida", "doco"]
LABEL = {"source": "Source", "tent": "Tent", "eata": "EATA", "eatacome": "E-COME", "sar": "SAR", "sarcome": "S-COME",
         "ostta": "OSTTA", "eataunient": "UniEnt", "stamp": "STAMP", "dpcore": "DPCore", "cotta": "CoTTA", "vida": "ViDA",
         "doco": "DOCO"}
UPDATE = {"source": "–", "tent": "Norm", "eata": "Norm", "eatacome": "Norm", "sar": "Norm", "sarcome": "Norm", "ostta": "Norm",
          "eataunient": "Norm", "stamp": "Norm", "dpcore": "Prompts", "cotta": "All", "vida": "Adapters", "doco": "Prompts"}
BLOCKED = {"vida": "BLOCKED (ViDA checkpoint missing)"}
STREAMS = ["places365", "textures", "inaturalist", "sun", "ssb-hard", "ninco_ood_classes"]
ST_T2 = dict(zip(STREAMS, ["places365", "textures", "inaturalist", "sun", "ssb_hard", "ninco"]))
ST_SHORT = dict(zip(STREAMS, ["Places.", "Texture", "iNatur.", "SUN", "SSB-H.", "NINCO"]))
CORR = {"imagenet_c": ["gaussian_noise", "shot_noise", "impulse_noise", "defocus_blur", "glass_blur", "motion_blur", "zoom_blur",
                       "snow", "frost", "fog", "brightness", "contrast", "elastic_transform", "pixelate", "jpeg_compression"],
        "laion_c": ["mosaic", "vertical_lines", "glitched", "luminance", "geometric_shapes", "sticker"]}
BN = {"imagenet_c": "IN-C", "laion_c": "LAION-C"}
K2_WALL_NOTE = ("; wall time includes CPU thread contention of the K2 float64 numpy step without DINOv2 (GPU compute ~70 s/domain, same as DOCO+P1; "
                "diagnostic OPENBLAS_NUM_THREADS=1 gives ~118 s, PACE_FINAL/13_online/ONLINE_CHECK.md:146); protocol unchanged, perlu keputusan")
OURS = {"DOCO+P1": ("DOCO+P1", "A0", "Prompts", 1), "PACE w/o DINOv2": ("F+K2", "VIT_K2", "Prompts", 1),
        "DOCO+DINOv2": ("DOCO+DINOv2", "A0_DINO", "Prompts", 2), "PACE": ("F+K2+DINOv2", "PACE", "Prompts", 2),
        "TRIADE+DINOv2+K2": ("TRIADE+DINOv2+K2", None, "Prompts (x2)", 3)}
EFF_OURS_ROW = {"A0": "DOCO+P1", "VIT_K2": "PACE w/o DINOv2", "A0_DINO": "DOCO+DINOv2", "PACE": "PACE"}
MET = ("acc", "auroc", "h")


def hm(a, u):
    return 2 * a * u / (a + u) if a + u > 0 else 0.0


def lse(L):
    L = L.astype(np.float64); m = L.max(1, keepdims=True)
    return (m + np.log(np.exp(L - m).sum(1, keepdims=True)))[:, 0]


def run_dir(bench, m, st):
    return (RUNS10 if m in REUSED else RUNS18) / bench / m / "s1" / st


def git_commit():
    return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip()


def shared_flags():
    """(bench, method) -> other compute processes at stream start, from acc18.log (PART 18 runs)."""
    f = OUT / "acc18.log"; out = {}
    if f.is_file():
        for ln in f.read_text().splitlines():
            p = ln.split("\t")
            if len(p) >= 5 and p[1] == "START":
                out[(p[2], p[3])] = int(p[4].split("=")[1]) > 0
    return out


# ---------------------------------------------------------------- accuracy (natives)
def native_rows():
    rows, sh, commit = [], shared_flags(), git_commit()
    for bench in ("imagenet_c", "laion_c"):
        for m in NATIVE:
            cfg = REPO / "imagenet/cfgs" / f"ood_{m}.yaml"
            chash = hashlib.sha256(cfg.read_bytes()).hexdigest()[:16]
            for st in STREAMS:
                d = run_dir(bench, m, st)
                S = json.loads((d / "STREAM.json").read_text()) if (d / "STREAM.json").is_file() else None
                lj = json.loads((d / "launch.json").read_text()) if (d / "launch.json").is_file() else {}
                status = BLOCKED.get(m) or ("OK" if (S and S.get("complete")) else "pending")
                base = {"run_id": f"{bench}/{m}/s1/{st}", "method": m, "benchmark": bench, "seed": 1, "OOD": st,
                        "config_hash": chash, "git_commit": commit, "gc": bool(lj.get("gc")),
                        "gpu_shared": "" if m in REUSED else sh.get((bench, m), ""),
                        "source": "PART 10 (reused)" if m in REUSED else "PART 18"}
                if status != "OK":
                    rows.append({**base, "status": status}); continue
                nd = len(CORR[bench]); rt = lj.get("wall_s", float("nan")) / nd
                for i, c in enumerate(CORR[bench]):
                    k = f"{i:02d}_{c}"
                    z = np.load(d / f"{k}.npz"); j = json.loads((d / f"{k}.json").read_text())
                    L, s, y = z["logits"], z["score_native"], z["labels"]; kn = y >= 0
                    acc = 100 * float((L.argmax(1)[kn] == y[kn]).mean())
                    un = 100 * float(roc_auc_score(kn, s)); ue = 100 * float(roc_auc_score(kn, lse(L)))
                    gate = abs(acc / 100 - j["metrics"]["acc"]) <= 1e-6 and abs(ue / 100 - j["metrics"]["auc_energy"]) <= 1e-6
                    rows.append({**base, "corruption": c, "domain_pos": i, "n": int(len(y)), "ACC": acc, "AUROC_native": un,
                                 "AUROC_energy": ue, "H_native": 100 * hm(acc / 100, un / 100), "H_energy": 100 * hm(acc / 100, ue / 100),
                                 "runtime_sec": rt, "VRAM": "", "gate_d_acc": abs(acc / 100 - j["metrics"]["acc"]),
                                 "gate_d_auc_energy": abs(ue / 100 - j["metrics"]["auc_energy"]), "status": "OK" if (gate and j["finite"] and j["order_verified"]) else "FLAG"})
    return rows


# ---------------------------------------------------------------- ours (seed 1 per domain; 3-seed copied)
def ours_rows():
    from research_integration.port_5080 import tables_part2 as T2
    out = []
    for bench in ("imagenet_c", "laion_c"):
        for st in STREAMS:
            ref = T2.stream_seed(bench, ST_T2[st], 1)
            if not ref:
                continue
            for i, r in enumerate(ref):
                for name, (arm, *_r) in OURS.items():
                    if f"{arm}|auroc" in r:
                        out.append({"method": name, "benchmark": bench, "OOD": st, "domain_pos": i, "ACC": r[f"{arm}|acc"],
                                    "AUROC": r[f"{arm}|auroc"], "H": r[f"{arm}|h"]})
    return out


def ours_3seed():
    d = json.loads((HERE / "TABLES_PART2_5080.json").read_text())
    res = {}
    for bench, tab in (("imagenet_c", "table1"), ("laion_c", "table2")):
        for name, (arm, *_r) in OURS.items():
            t = d[tab]
            res[(name, bench)] = {"per_ood": {st: (t.get(f"{arm}|{ST_T2[st]}|acc"), t.get(f"{arm}|{ST_T2[st]}|auroc")) for st in STREAMS},
                                  "acc": t.get(f"{arm}|avg|acc"), "auroc": t.get(f"{arm}|avg|auroc"), "h": t.get(f"{arm}|avg|h")}
    return res


# ---------------------------------------------------------------- aggregation
def agg_native(rows, score):
    """(method, bench) -> {per_ood: {st: (acc, auroc)}, acc, auroc, h} (mean over domains, then over streams); None if incomplete."""
    res = {}
    for bench in ("imagenet_c", "laion_c"):
        for m in NATIVE:
            rr = [r for r in rows if r["method"] == m and r["benchmark"] == bench]
            if not rr or any(r["status"] not in ("OK", "FLAG") for r in rr) or len({r["OOD"] for r in rr}) < 6:
                res[(m, bench)] = None; continue
            per = {}
            hs = []
            for st in STREAMS:
                s = [r for r in rr if r["OOD"] == st]
                per[st] = (np.mean([r["ACC"] for r in s]), np.mean([r[f"AUROC_{score}"] for r in s]))
                hs.append(np.mean([r[f"H_{score}"] for r in s]))
            res[(m, bench)] = {"per_ood": per, "acc": float(np.mean([v[0] for v in per.values()])),
                               "auroc": float(np.mean([v[1] for v in per.values()])), "h": float(np.mean(hs))}
    return res


def agg_ours_s1(orows):
    res = {}
    for bench in ("imagenet_c", "laion_c"):
        for name in OURS:
            rr = [r for r in orows if r["method"] == name and r["benchmark"] == bench]
            if len({r["OOD"] for r in rr}) < 6:
                res[(name, bench)] = None; continue
            per = {st: (np.mean([r["ACC"] for r in rr if r["OOD"] == st]), np.mean([r["AUROC"] for r in rr if r["OOD"] == st]))
                   for st in STREAMS}
            res[(name, bench)] = {"per_ood": per, "acc": float(np.mean([v[0] for v in per.values()])),
                                  "auroc": float(np.mean([v[1] for v in per.values()])),
                                  "h": float(np.mean([np.mean([r["H"] for r in rr if r["OOD"] == st]) for st in STREAMS]))}
    return res


# ---------------------------------------------------------------- formatting
def marks(vals):
    """index -> 'b' (best) / 'u' (second) over the non-None values (higher is better)."""
    v = sorted({round(x, 2) for x in vals if x is not None}, reverse=True)
    return {i: ("b" if round(x, 2) == v[0] else "u" if len(v) > 1 and round(x, 2) == v[1] else "")
            for i, x in enumerate(vals) if x is not None}


def fmt(x, mk="", tex=False, nd=2):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "–"
    s = f"{x:.{nd}f}"
    if mk == "b":
        return f"\\textbf{{{s}}}" if tex else f"**{s}**"
    if mk == "u":
        return f"\\underline{{{s}}}" if tex else f"<u>{s}</u>"
    return s


def table_baselines(nat, ours1, ours3, bench, score, tex=False):
    names = [(LABEL[m], nat[(m, bench)], m) for m in NATIVE] + \
            [(f"{n} (ours, s1)†", ours1[(n, bench)], n) for n in ("PACE", "TRIADE+DINOv2+K2")] + \
            [(f"{n} (ours, 3-seed, copied)†", ours3[(n, bench)], n) for n in ("PACE", "TRIADE+DINOv2+K2")]
    cols = []
    for st in STREAMS:
        cols += [("acc", st), ("auroc", st)]
    cols += [("acc", None), ("auroc", None), ("h", None)]

    def val(e, c):
        if e is None:
            return None
        return e["per_ood"][c[1]][0 if c[0] == "acc" else 1] if c[1] else e[c[0]]
    grid = [[val(e, c) for c in cols] for _, e, _ in names]
    mk = [marks([grid[i][j] for i in range(len(grid))]) for j in range(len(cols))]
    hdr = ["Method"] + [f"{ST_SHORT[c[1]]} {c[0].upper()}" if c[1] else f"Avg. {c[0].upper()}" for c in cols]
    lines = []
    if tex:
        lines += ["\\begin{tabular}{l" + "c" * len(cols) + "}", "\\toprule", " & ".join(hdr).replace("_", "\\_") + " \\\\", "\\midrule"]
    else:
        lines += ["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
    for i, (n, e, m) in enumerate(names):
        if e is None:
            cells = [BLOCKED.get(m, "pending")] + [""] * (len(cols) - 1)
        else:
            cells = [fmt(grid[i][j], mk[j].get(i, ""), tex) for j in range(len(cols))]
        if tex:
            lines.append(" & ".join([n.replace("_", "\\_").replace("†", "$^\\dagger$")] + cells) + " \\\\")
        else:
            lines.append("| " + " | ".join([n] + cells) + " |")
    if tex:
        lines += ["\\bottomrule", "\\end{tabular}"]
    return lines


# ---------------------------------------------------------------- efficiency
def eff_summary():
    f = OUT / "efficiency_runs.csv"
    if not f.is_file():
        return {}
    rows = list(csv.DictReader(f.open()))
    res = {}
    for r in rows:
        res.setdefault((r["row"], r["bench"]), []).append(r)
    summ = {}
    for k, rr in res.items():
        ok = [r for r in rr if r["status"] == "OK"]
        e = {"n_ok": len(ok), "status": "OK" if ok else (rr[-1]["status"] if rr else "pending"),
             "nvml_at_fail": max([int(r["nvml_peak_mib"]) for r in rr if r["status"] != "OK" and r["nvml_peak_mib"]] or [0])}
        for c in ("s_domain01", "ms_img", "nvml_peak_mib", "torch_alloc_peak_mib", "torch_reserved_peak_mib"):
            v = [float(r[c]) for r in ok if r[c] != ""]
            e[c] = (float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else 0.0) if v else None
        summ[k] = e
    return summ


def eff_rows(summ):
    """List of efficiency-table rows: name, method key, update, encoders, per bench {mem, mem_sd, t, t_sd, rel_tent, rel_doco, reserved}."""
    out = []

    def cell(rowkey, bench):
        e = summ.get((rowkey, bench))
        if not e or not e["s_domain01"]:
            return None
        return {"mem": e["nvml_peak_mib"][0], "mem_sd": e["nvml_peak_mib"][1], "t": e["s_domain01"][0], "t_sd": e["s_domain01"][1],
                "reserved": e["torch_reserved_peak_mib"][0], "n": e["n_ok"]}
    for m in NATIVE:
        rk = "cotta (GC)" if m == "cotta" else m
        out.append({"name": LABEL[m], "key": m, "update": UPDATE[m], "enc": 1, "native": True,
                    "cells": {b: cell(rk, b) for b in ("imagenet_c", "laion_c")},
                    "note": BLOCKED.get(m, "plain: OOM at 16 GB; numbers with gradient checkpointing (GC)" if m == "cotta" else "")})
    for name, (arm, cfg, upd, enc) in OURS.items():
        if cfg:
            out.append({"name": name, "key": name, "update": upd, "enc": enc, "native": False,
                        "cells": {b: cell(cfg_row(cfg), b) for b in ("imagenet_c", "laion_c")},
                        "note": "P1 is part of the method" + (K2_WALL_NOTE if cfg == "VIT_K2" else "")})
    tri = {}
    for b in ("imagenet_c", "laion_c"):
        parts = [cell("PACE w/o DINOv2", b), cell("TRIADE branch PO_LR_ALL+K2", b), cell("DINOv2-L alone", b)]
        if all(parts):
            tri[b] = {"t": sum(p["t"] for p in parts), "t_sd": float(np.sqrt(sum(p["t_sd"] ** 2 for p in parts))),
                      "mem": max(p["mem"] for p in parts), "mem_sd": 0.0, "mem_parallel": sum(p["mem"] for p in parts),
                      "reserved": max(p["reserved"] for p in parts), "n": min(p["n"] for p in parts)}
        else:
            tri[b] = None
    out.append({"name": "TRIADE+DINOv2+K2", "key": "TRIADE+DINOv2+K2", "update": "Prompts (x2)", "enc": 3, "native": False,
                "cells": tri, "note": "COMPOSED, not measured: time = sum of PACE w/o DINOv2 + PO_LR_ALL+K2 + DINOv2 alone; memory = sequential max (parallel sum in brackets)" + K2_WALL_NOTE})
    out.append({"name": "DINOv2-L alone (frozen)", "key": "DINOv2-L alone", "update": "–", "enc": 1, "native": False,
                "cells": {b: cell("DINOv2-L alone", b) for b in ("imagenet_c", "laion_c")}, "note": "breakdown component"})
    return out


def cfg_row(cfg):
    return EFF_OURS_ROW[cfg]


def metric_lookup(nat_n, nat_e, ours1, ours3, key, bench):
    if key in OURS:
        return ours1.get((key, bench)), ours3.get((key, bench)), None
    return nat_n.get((key, bench)), None, nat_e.get((key, bench))


def table_efficiency(rows, nat_n, nat_e, ours1, ours3, tex=False):
    tent = {b: (rows[[r["key"] for r in rows].index("tent")]["cells"][b] or {}).get("t") for b in ("imagenet_c", "laion_c")}
    doco = {b: (rows[[r["key"] for r in rows].index("doco")]["cells"][b] or {}).get("t") for b in ("imagenet_c", "laion_c")}
    hdr = ["Method", "Update", "Enc.", "Memory MB IN-C", "Memory MB LAION", "Time rel. Tent IN-C", "Time rel. Tent LAION",
           "ACC IN-C", "ACC LAION", "AUROC IN-C", "AUROC LAION", "H IN-C", "H LAION", "s/domain IN-C", "s/domain LAION",
           "rel. DOCO IN-C", "rel. DOCO LAION", "torch reserved MB IN-C", "torch reserved MB LAION",
           "AUROC energy IN-C", "AUROC energy LAION", "H energy IN-C", "H energy LAION", "ours 3-seed ACC/AUROC/H IN-C",
           "ours 3-seed ACC/AUROC/H LAION"]
    body, csvrows = [], []
    for r in rows:
        c = r["cells"]; line = [r["name"], r["update"], str(r["enc"])]
        for b in ("imagenet_c", "laion_c"):
            x = c.get(b)
            if r["key"] == "cotta" and x:
                line.append(f"OOM (plain) / {x['mem']:.0f} GC")
            elif r["key"] == "TRIADE+DINOv2+K2" and x:
                line.append(f"{x['mem']:.0f} [{x['mem_parallel']:.0f}]")
            else:
                line.append(f"{x['mem']:.0f} ± {x['mem_sd']:.0f}" if x else ("–" if r["key"] in BLOCKED else "pending"))
        for b in ("imagenet_c", "laion_c"):
            x = c.get(b)
            line.append(f"{x['t'] / tent[b]:.2f}" if (x and tent[b]) else ("–" if r["key"] in BLOCKED else "pending"))
        vals = {}
        for b in ("imagenet_c", "laion_c"):
            a, a3, e = metric_lookup(nat_n, nat_e, ours1, ours3, r["key"], b)
            vals[b] = (a, a3, e)
        for met in MET:
            for b in ("imagenet_c", "laion_c"):
                a = vals[b][0]
                line.append(fmt(a[met]) if a else ("–" if r["key"] in BLOCKED or r["key"] == "DINOv2-L alone" else "pending"))
        for b in ("imagenet_c", "laion_c"):
            x = c.get(b); line.append(f"{x['t']:.1f}" if x else "–")
        for b in ("imagenet_c", "laion_c"):
            x = c.get(b); line.append(f"{x['t'] / doco[b]:.2f}" if (x and doco[b]) else "–")
        for b in ("imagenet_c", "laion_c"):
            x = c.get(b); line.append(f"{x['reserved']:.0f}" if x else "–")
        for met in ("auroc", "h"):
            for b in ("imagenet_c", "laion_c"):
                e = vals[b][2]; line.append(fmt(e[met]) if e else ("= main" if r["key"] in OURS else "–"))
        for b in ("imagenet_c", "laion_c"):
            a3 = vals[b][1]
            line.append(f"{a3['acc']:.2f} / {a3['auroc']:.2f} / {a3['h']:.2f}" if a3 and a3.get("h") is not None else "–")
        body.append(line); csvrows.append(dict(zip(hdr, line)))
    if tex:
        keep = list(range(13))
        lines = ["\\begin{tabular}{lll" + "c" * 10 + "}", "\\toprule", " & ".join(hdr[i] for i in keep) + " \\\\", "\\midrule"]
        for ln in body:
            lines.append(" & ".join(ln[i].replace("±", "$\\pm$").replace("_", "\\_") for i in keep) + " \\\\")
        lines += ["\\bottomrule", "\\end{tabular}"]
    else:
        lines = ["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)] + ["| " + " | ".join(ln) + " |" for ln in body]
    return lines, csvrows, tent, doco


# ---------------------------------------------------------------- paired
def paired(rows_nat, orows, nat_n):
    res = []
    for bench in ("imagenet_c", "laion_c"):
        cand = {m: v["h"] for (m, b), v in nat_n.items() if b == bench and v}
        strongest = max(cand, key=cand.get) if cand else None
        comps = [("PACE", "doco"), ("PACE w/o DINOv2", "doco"), ("TRIADE+DINOv2+K2", "doco")]
        if strongest:
            comps.append(("PACE", strongest))
        for ours, m in comps:
            for met, ncol in (("acc", "ACC"), ("auroc", "AUROC_native"), ("h", "H_native")):
                units = {}
                for st in STREAMS:
                    o = {r["domain_pos"]: r[met.upper() if met != "auroc" else "AUROC"] for r in orows
                         if r["method"] == ours and r["benchmark"] == bench and r["OOD"] == st}
                    n = {r["domain_pos"]: r[ncol] for r in rows_nat if r["method"] == m and r["benchmark"] == bench and r["OOD"] == st
                         and r["status"] in ("OK", "FLAG")}
                    if o and n and set(o) == set(n):
                        units[st] = [o[k] - n[k] for k in sorted(o)]
                if len(units) == 6:
                    b = boot(units)
                    wins = sum(int(x > 0) for v in units.values() for x in v)
                    res.append({"bench": bench, "ours": ours, "comparator": m, "strongest": m == strongest, "metric": met,
                                "mean": b["mean"], "ci_lo": b["ci_lo"], "ci_hi": b["ci_hi"], "p": b["p"], "wins": wins,
                                "n_units": b["n_units"], "n_clusters": b["n_clusters"]})
    return res


# ---------------------------------------------------------------- figures
def place_labels(fig, ax, pts):
    """Greedy label placement: for each (x, y, text), pick the offset whose text box overlaps least with the boxes and
    markers already placed (display coordinates). Presentation only; no data change."""
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    cand = [(5, 3), (-5, 3), (5, -10), (-5, -10), (6, 10), (-6, 10), (6, -17), (-6, -17), (10, 17), (-10, 17), (12, -24), (-12, -24)]
    marks = [ax.transData.transform((x, y)) for x, y, _ in pts]
    taken = [(mx - 7, my - 7, mx + 7, my + 7) for mx, my in marks]
    axbb = ax.get_window_extent(rend)

    def ov(b, c):
        return max(0.0, min(b[2], c[2]) - max(b[0], c[0])) * max(0.0, min(b[3], c[3]) - max(b[1], c[1]))
    for (x, y, t), (mx, my) in sorted(zip(pts, marks), key=lambda z: -z[1][1]):
        best = None
        for dx, dy in cand:
            ha = "left" if dx >= 0 else "right"
            a = ax.annotate(t, (x, y), fontsize=5.5, xytext=(dx, dy), textcoords="offset points", ha=ha, va="bottom",
                            arrowprops=dict(arrowstyle="-", lw=0.3, color="#888888", shrinkA=0, shrinkB=2))
            bb = a.get_window_extent(rend)
            b = (bb.x0, bb.y0, bb.x1, bb.y1)
            cost = sum(ov(b, c) for c in taken) + 1e3 * (b[0] < axbb.x0 or b[2] > axbb.x1 or b[3] > axbb.y1 or b[1] < axbb.y0)
            if best is None or cost < best[0]:
                if best is not None:
                    best[1].remove()
                best = (cost, a, b)
            else:
                a.remove()
            if cost == 0:
                break
        taken.append(best[2])


def figures(effrows, nat_n, ours1, tent):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.spines.top": False, "axes.spines.right": False})
    shape = {1: "o", 2: "s", 3: "^"}
    made = []
    for fig_id, xkey, xlabel in (("F1", "t", "Time per domain relative to Tent (domain 01, ×)"),
                                 ("F2", "mem", "Peak GPU memory, NVML (MB)")):
        for met, ml in (("acc", "ACC (%)"), ("auroc", "AUROC (%)"), ("h", "H-score (%)")):
            fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.1))
            per_ax = []
            for ax, b in zip(axes, ("imagenet_c", "laion_c")):
                pts = []
                for r in effrows:
                    x = r["cells"].get(b)
                    a = ours1.get((r["key"], b)) if r["key"] in OURS else nat_n.get((r["key"], b))
                    if not x or not a:
                        continue
                    xv = x[xkey] / tent[b] if xkey == "t" else x["mem"]
                    col = "#c0392b" if not r["native"] else "#4a4a4a"
                    ax.scatter(xv, a[met], marker=shape[r["enc"]], s=28 if not r["native"] else 18, color=col, zorder=3)
                    pts.append((xv, a[met], r["name"].replace(" (frozen)", "")))
                ax.set_title(BN[b]); ax.set_xlabel(xlabel); ax.set_ylabel(ml)
                if xkey == "t":
                    ax.set_xscale("log")
                ax.margins(x=0.12, y=0.08)
                ax.grid(alpha=0.3, lw=0.4)
                per_ax.append((ax, pts))
            h = [axes[1].scatter([], [], marker=m, color=c) for m, c in (("o", "k"), ("s", "k"), ("^", "k"), ("o", "#c0392b"))]
            fig.legend(h, ["1 encoder", "2 encoders", "3 encoders (composed)", "ours (P1)"], loc="lower center", ncol=4,
                       fontsize=6.5, frameon=False)
            fig.tight_layout(rect=(0, 0.07, 1, 1))
            for ax, pts in per_ax:
                place_labels(fig, ax, pts)
            for ext in ("pdf", "png"):
                p = OUT / f"fig18_{fig_id}_{met}.{ext}"; fig.savefig(p, dpi=300); made.append(p.name)
            plt.close(fig)
    # F3 breakdown
    cel = {r["key"]: r["cells"] for r in effrows}
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 4.2))
    for j, b in enumerate(("imagenet_c", "laion_c")):
        def g(k, f):
            x = cel.get(k, {}).get(b)
            return x[f] if x else None
        pw, tri_v = g("PACE w/o DINOv2", "t"), None
        bars = []
        if g("DOCO+P1", "t") and g("DOCO+DINOv2", "t"):
            bars.append(("DOCO+DINOv2", g("DOCO+P1", "t"), g("DOCO+DINOv2", "t") - g("DOCO+P1", "t"),
                         g("DOCO+P1", "mem"), g("DOCO+DINOv2", "mem") - g("DOCO+P1", "mem")))
        if pw and g("PACE", "t"):
            bars.append(("PACE", pw, g("PACE", "t") - pw, g("PACE w/o DINOv2", "mem"), g("PACE", "mem") - g("PACE w/o DINOv2", "mem")))
        if cel.get("TRIADE+DINOv2+K2", {}).get(b):
            br = summ_cache.get(("TRIADE branch PO_LR_ALL+K2", b))
            if br and br["s_domain01"] and pw and g("DINOv2-L alone", "t"):
                vit_t = pw + br["s_domain01"][0]
                bars.append(("TRIADE (composed)", vit_t, g("DINOv2-L alone", "t"), g("PACE w/o DINOv2", "mem") + br["nvml_peak_mib"][0],
                             g("DINOv2-L alone", "mem")))
        for i, (q, lab) in enumerate(((1, "Time per domain (s)"), (3, "Peak GPU memory, NVML (MB)"))):
            ax = axes[i, j]
            names = [x[0] for x in bars]
            ax.bar(names, [x[q] for x in bars], color="#7f8c8d", label="ViT-B part")
            ax.bar(names, [x[q + 1] for x in bars], bottom=[x[q] for x in bars], color="#c0392b", label="DINOv2-L part")
            ax.set_ylabel(lab); ax.set_title(BN[b]); ax.tick_params(axis="x", labelsize=6)
            if i == 0 and j == 1:
                ax.legend(fontsize=6, frameon=False)
    fig.text(0.5, 0.005, "TRIADE memory: parallel sum of its parts (composed, not measured). DINOv2 part = difference to the ViT-B-only row.",
             ha="center", fontsize=6)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    for ext in ("pdf", "png"):
        p = OUT / f"fig18_F3_breakdown.{ext}"; fig.savefig(p, dpi=300); made.append(p.name)
    plt.close(fig)
    return made


summ_cache = {}


def write_csv(p, rows):
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with p.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, lineterminator="\n"); w.writeheader(); w.writerows(rows)


def main():
    global summ_cache
    rows = native_rows()
    write_csv(OUT / "baselines_per_domain.csv", rows)
    orows = ours_rows()
    write_csv(OUT / "ours_seed1_per_domain.csv", orows)
    nat_n, nat_e = agg_native(rows, "native"), agg_native(rows, "energy")
    ours1, ours3 = agg_ours_s1(orows), ours_3seed()
    md = ["# PART 18 (A18): native comparators on the RTX 5080, seed 1", "",
          "Generated by `baselines18/report18.py`. Comparators run NATIVE (A0 transform, native cfg, native evaluator, no P1, "
          "no tuning; PART 10 runs reused for OSTTA / UniEnt / DOCO). Mean over domains, then over the 6 OOD streams. "
          "**Bold** = best, <u>underline</u> = second (per column, all rows). † our systems: P1 preprocessing is part of the "
          "method; their AUROC is the system's own score (no native/energy split); s1 = seed 1 via tables_part2.stream_seed, "
          "3-seed = copied from TABLES_PART2_5080.json. CoTTA ran with gradient checkpointing (plain OOM at 16 GB, numerics identical). "
          "ViDA BLOCKED (checkpoint missing).", ""]
    tex = []
    for bench in ("imagenet_c", "laion_c"):
        for score in ("native", "energy"):
            md += [f"## {BN[bench]}, AUROC/H with the {score} score", ""] + table_baselines(nat_n if score == "native" else nat_e, ours1, ours3, bench, score) + [""]
            tex += [f"% {BN[bench]} {score}"] + table_baselines(nat_n if score == "native" else nat_e, ours1, ours3, bench, score, tex=True) + [""]
    flags = [r["run_id"] + " " + r.get("corruption", "") for r in rows if r["status"] == "FLAG"]
    md += [f"Recompute gate (ACC, AUROC-energy vs native log, 1e-6): {'PASS' if not flags else 'FLAG ' + str(flags[:5])}.", ""]
    if flags:
        fm = {}
        for r in rows:
            if r["status"] == "FLAG":
                k = (r["benchmark"], r["method"]); a, e = fm.get(k, (0.0, 0.0, 0))[:2]
                fm[k] = (max(a, r["gate_d_acc"]), max(e, r["gate_d_auc_energy"]), fm.get(k, (0, 0, 0))[2] + 1)
        md += ["Flagged domains (tolerance unchanged; table cells are the recomputed values, as for every method): " + "; ".join(
            f"{b}/{m}: {n} domains, max |d ACC| {a:.1e}, max |d AUROC-energy| {e:.1e} (fraction)" for (b, m), (a, e, n) in sorted(fm.items())) + ".", ""]
    (OUT / "TABLE_BASELINES_5080.md").write_text("\n".join(md) + "\n")
    (OUT / "TABLE_BASELINES_5080.tex").write_text("\n".join(tex) + "\n")
    summ_cache = eff_summary()
    effr = eff_rows(summ_cache)
    lines, csvrows, tent, doco = table_efficiency(effr, nat_n, nat_e, ours1, ours3)
    tl, _, _, _ = table_efficiency(effr, nat_n, nat_e, ours1, ours3, tex=True)
    write_csv(OUT / "efficiency_summary.csv", csvrows)
    notes = [f"- {r['name']}: {r['note']}" for r in effr if r["note"]]
    reps = {k: v["n_ok"] for k, v in summ_cache.items()}
    pr = paired(rows, orows, nat_n)
    write_csv(OUT / "paired18.csv", pr) if pr else None
    emd = ["# PART 18 (A18): efficiency table, RTX 5080 (DOCO-table format)", "",
           "Workload: Textures, seed 1, domain 01 (IN-C shot_noise / LAION-C vertical_lines), domain 00 = warm-up (natives) or "
           "stored boundary (ours). Fresh process per measurement, GPU idle before each start, 3 repeats (Latin-square order), "
           "mean ± sd. Memory = peak per-process NVML (nvidia-smi -lms 50), MB = MiB. Time (rel.) = s per domain 01 / Tent on the "
           "same benchmark. ACC / AUROC / H: comparators seed 1 over all 6 streams (native score; energy in extra columns); ours seed 1 "
           "(main) and the 3-seed mean copied from TABLES_PART2_5080 (last columns). Native rows: logit dump ON (no switch in the "
           "wrapper; same for all). Our rows: P1 preprocessing is part of the method.", ""] + lines + ["", "Notes:"] + notes + \
          ["", f"Successful repeats per (row, bench): {json.dumps({f'{k[0]}|{k[1]}': v for k, v in reps.items()})}", ""]
    # two-encoder breakdown
    def mean_of(k, b, f):
        e = summ_cache.get((k, b)); return e[f][0] if e and e[f] else None
    bd = ["## Two-encoder breakdown (same workload)", "", "| Bench | DINOv2-L alone s | DINOv2-L alone MB | PACE − PACE w/o DINOv2 s | MB | DOCO+DINOv2 − DOCO+P1 s | MB |",
          "|---|---|---|---|---|---|---|"]
    for b in ("imagenet_c", "laion_c"):
        def d(a, c, f):
            x, y = mean_of(a, b, f), mean_of(c, b, f)
            return f"{x - y:+.1f}" if x is not None and y is not None else "pending"
        da, dm = mean_of("DINOv2-L alone", b, "s_domain01"), mean_of("DINOv2-L alone", b, "nvml_peak_mib")
        bd.append(f"| {BN[b]} | {da:.1f} | {dm:.0f} | " if da is not None else f"| {BN[b]} | pending | pending | ")
        bd[-1] += f"{d('PACE', 'PACE w/o DINOv2', 's_domain01')} | {d('PACE', 'PACE w/o DINOv2', 'nvml_peak_mib')} | " \
                  f"{d('DOCO+DINOv2', 'DOCO+P1', 's_domain01')} | {d('DOCO+DINOv2', 'DOCO+P1', 'nvml_peak_mib')} |"
    emd += bd + [""]
    if pr:
        emd += ["## Paired (descriptive, seed 1, per-domain units, cluster bootstrap over the 6 streams, B 10000)", "",
                "| Bench | Comparison | Metric | mean Δ | CI95 | wins |", "|---|---|---|---|---|---|"]
        for p in pr:
            emd.append(f"| {BN[p['bench']]} | {p['ours']} − {LABEL.get(p['comparator'], p['comparator'])}{' (strongest)' if p['strongest'] else ''} | "
                       f"{p['metric'].upper()} | {p['mean']:+.2f} | [{p['ci_lo']:+.2f}, {p['ci_hi']:+.2f}] | {p['wins']}/{p['n_units']} |")
        emd.append("")
        emd.append("Note: our systems are evaluated on the P1 sample lists and the natives on the native loader's samples (same "
                   "domains and streams); the pairing is by (stream, domain), descriptive only.")
    (OUT / "TABLE_EFFICIENCY_5080.md").write_text("\n".join(emd) + "\n")
    (OUT / "TABLE_EFFICIENCY_5080.tex").write_text("\n".join(tl) + "\n")
    made = figures(effr, nat_n, ours1, tent) if all(tent.values()) else []
    man = {"git_commit": git_commit(), "inputs": {"runs18": str(RUNS18), "runs10": str(RUNS10)},
           "native_status": {f"{m}|{b}": ("OK" if v else "pending/BLOCKED") for (m, b), v in nat_n.items()},
           "outputs": sorted(p.name for p in OUT.glob("*") if p.is_file()), "figures": made, "flags": flags}
    (OUT / "MANIFEST18.json").write_text(json.dumps(man, indent=1) + "\n")
    print(json.dumps({"natives_complete": sum(1 for v in nat_n.values() if v), "eff_rows": len(summ_cache), "paired": len(pr),
                      "figures": len(made), "flags": len(flags)}))


if __name__ == "__main__":
    main()
