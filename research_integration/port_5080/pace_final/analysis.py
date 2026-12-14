"""PACE final stage 2 analysis (CPU): CSVs, parity gate, cluster-bootstrap statistics from posthoc.py outputs.

Parity gate (PART5 section 3): E1/E2 cells must reproduce TABLES_PART2_5080.json tables 1-2 (max |diff| = 0.0000) before
any reuse. Statistics (frozen_config.yaml): unit = benchmark x stream x seed (domains averaged), 95% cluster bootstrap over
streams (seeds inside), B 10000, rng 0, two-sided p = 2 min(P(d* <= 0), P(d* >= 0)) floored at 1/B, Holm over the primary family.
Writes $VRDD_5080_ROOT/PACE_FINAL_EXPERIMENTS/<NN_stage>/*.csv and mirrors csv/json to research_integration/port_5080/PACE_FINAL/.
  python -B -m research_integration.port_5080.pace_final.analysis
"""
from __future__ import annotations

import csv
import json
import os
import subprocess
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
EXP = Path(os.environ["VRDD_5080_ROOT"]) / "PACE_FINAL_EXPERIMENTS"
MIR = REPO / "research_integration/port_5080/PACE_FINAL"
ST = ["places365", "textures", "inaturalist", "sun", "ssb_hard", "ninco"]
CONF = {"imagenet_c": ST[1:], "laion_c": ST}
CORR_C = ["gaussian_noise", "shot_noise", "impulse_noise", "defocus_blur", "glass_blur", "motion_blur", "zoom_blur", "snow",
          "frost", "fog", "brightness", "contrast", "elastic_transform", "pixelate", "jpeg_compression"]
GROUP = {**{c: "noise" for c in CORR_C[:3]}, **{c: "blur" for c in CORR_C[3:7]}, **{c: "weather" for c in CORR_C[7:11]},
         **{c: "digital" for c in CORR_C[11:]}}
E1NAME = {"M1": ("E2", "A000"), "M2": ("E2", "A110"), "M3": ("E1", "M3"), "M4": ("E2", "A001"), "M5": ("E2", "A111"),
          "M6": ("E1", "M6"), "M7": ("E1", "M7")}
LABEL = {"M0": "Source-only ViT", "M1": "DOCO", "M2": "PACE core (F+K2)", "M3": "DINOv2-L frozen", "M4": "DOCO+DINO",
         "M5": "PACE+DINO", "M6": "TRIADE+DINO", "M7": "TRIADE+K2+DINO"}
PARITY = {"DOCO+P1": ("E2", "A000"), "DINOv2-L": ("E1", "M3"), "F": ("E2", "A100"), "F+K2": ("E2", "A110"), "TRIADE": ("E1", "TRIADE"),
          "TRIADE+K2": ("E1", "TRIADE+K2"), "DOCO+DINOv2": ("E2", "A001"), "F+DINOv2": ("E2", "A101"), "F+K2+DINOv2": ("E2", "A111"),
          "TRIADE+DINOv2": ("E1", "M6"), "TRIADE+DINOv2+K2": ("E1", "M7"), "DOCO+K2+DINOv2": ("E2", "A011")}
M = ("acc", "auroc", "h")
GIT = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip()


def load_m0():
    """M0 Source-only ViT (no adaptation, deterministic): one inference per domain, identical for seeds 1-3 (copied as 3 units so
    paired tests line up; seed variance is 0). Classification = argmax, detection = energy lse(logits), as for every arm."""
    from sklearn.metrics import roc_auc_score
    from research_integration.dual_backbone.final_system import hm, lse
    rows = []
    for bn in CONF:
        for st in ST:
            fs = sorted((EXP / "01_main/source" / bn / st).glob("*.npz"))
            if len(fs) != (15 if bn == "imagenet_c" else 6):
                return []
            for i, f in enumerate(fs):
                z = np.load(f); L = z["logits"].astype(np.float32); y = z["labels"]; kn = y >= 0
                acc = 100 * float((L.argmax(1)[kn] == y[kn]).mean()); u = 100 * float(roc_auc_score(kn, lse(L)))
                for sd in (1, 2, 3):
                    rows.append({"benchmark": bn, "stream": st, "seed": sd, "experiment": "E1", "arm": "M0", "domain_index": i,
                                 "domain": f.stem.split("_", 1)[1], "acc": acc, "auroc": u, "h": 100 * hm(acc / 100, u / 100)})
    return rows


def h3_units():
    """E3 test per-domain metrics from strong_method/LRF_SELECT.json arms (tables_part4.stream_seed, imported, unchanged)."""
    sel_f = REPO / "research_integration/strong_method/LRF_SELECT.json"
    if not sel_f.is_file():
        return None
    from research_integration.port_5080 import tables_part4 as T4
    sel = json.loads(sel_f.read_text())
    rows = []
    for arm in (sel["arm_reset"], sel["arm_persistent"]):
        for st in CONF["imagenet_c"]:
            for sd in (1, 2, 3):
                rr = T4.stream_seed(st, sd, arm)
                if rr is None:
                    return None
                rows += [{"arm": arm, "stream": st, "seed": sd, "domain_index": i, **r} for i, r in enumerate(rr)]
    return rows, sel


def load():
    rows, diag = [], []
    for f in sorted((EXP / "_posthoc").glob("*.json")):
        j = json.loads(f.read_text()); rows += j["rows"]; diag += j["diag"]
    m0 = load_m0()
    if m0:
        rows += m0; E1NAME["M0"] = ("E1", "M0")
    return rows, diag


UG = {}


def index(rows):
    D = {}
    for r in rows:
        D[(r["benchmark"], r["stream"], r["seed"], r["experiment"], r["arm"], r["domain_index"])] = r
        UG.setdefault((r["benchmark"], r["stream"], r["seed"], r["experiment"], r["arm"]), []).append(r)
    return D


def unit(D, bn, st, sd, ea, m="h"):
    v = [r[m] for r in UG.get((bn, st, sd) + tuple(ea), [])]
    return float(np.mean(v)) if v else None


def cell(D, bn, st, ea, m):
    u = [unit(D, bn, st, sd, ea, m) for sd in (1, 2, 3)]
    return float(np.mean(u)) if all(x is not None for x in u) else None


def boot(units, B=10000, seed=0):
    """units: {stream: [delta per seed]} -> mean, CI95, p (cluster bootstrap over streams)."""
    S = list(units)
    arr = [np.asarray(units[s], float) for s in S]
    mean = float(np.mean(np.concatenate(arr)))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(S), (B, len(S)))
    stat = np.array([np.mean(np.concatenate([arr[i] for i in row])) for row in idx])
    lo, hi = np.percentile(stat, [2.5, 97.5])
    p = max(2 * min((stat <= 0).mean(), (stat >= 0).mean()), 1 / B)
    return {"mean": mean, "ci_lo": float(lo), "ci_hi": float(hi), "p": float(min(p, 1.0)), "n_units": int(sum(len(a) for a in arr)), "n_clusters": len(S)}


def paired(D, bn, a, b, m="h", streams=None):
    units = {}
    for st in streams or CONF[bn]:
        da = [unit(D, bn, st, sd, a, m) for sd in (1, 2, 3)]; db = [unit(D, bn, st, sd, b, m) for sd in (1, 2, 3)]
        if any(x is None for x in da + db):
            return None
        units[st] = [x - y for x, y in zip(da, db)]
    r = boot(units)
    d = np.concatenate(list(units.values()))
    r.update(wins=int((d > 0).sum()), losses=int((d < 0).sum()), ties=int((d == 0).sum()))
    return r


def holm(ps):
    k = sorted(ps, key=lambda x: ps[x]); n = len(k); out, run = {}, 0.0
    for i, key in enumerate(k):
        run = max(run, min(1.0, (n - i) * ps[key])); out[key] = run
    return out


def wcsv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys, restval="", lineterminator="\n"); w.writeheader(); w.writerows(rows)
    mp = MIR / path.relative_to(EXP); mp.parent.mkdir(parents=True, exist_ok=True); mp.write_bytes(path.read_bytes())


def wjson(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True); path.write_text(json.dumps(obj, indent=1, default=float) + "\n")
    mp = MIR / path.relative_to(EXP); mp.parent.mkdir(parents=True, exist_ok=True); mp.write_bytes(path.read_bytes())


def parity(D):
    ref = json.loads((REPO / "research_integration/port_5080/TABLES_PART2_5080.json").read_text())
    out = {}
    for bn, tb in (("imagenet_c", "table1"), ("laion_c", "table2")):
        dif, n = [], 0
        for name, ea in PARITY.items():
            for st in ST:
                for m in M:
                    r = ref[tb].get(f"{name}|{st}|{m}")
                    if r is None:
                        continue
                    c = cell(D, bn, st, ea, m); n += 1
                    dif.append(abs(c - r) if c is not None else float("inf"))
        out[bn] = {"cells": n, "max_abs_diff": max(dif), "pass": bool(dif) and max(dif) == 0.0}
    out["pass"] = all(v["pass"] for v in out.values() if isinstance(v, dict))
    return out


def main():
    rows, diag = load()
    D = index(rows)
    par = parity(D)
    pr = json.loads((EXP / "00_protocol/parity_report.json").read_text()) if (EXP / "00_protocol/parity_report.json").is_file() else {}
    pr["E1_E2_cpu_parity"] = {"status": "PASS" if par["pass"] else "FAIL", **par}
    wjson(EXP / "00_protocol/parity_report.json", pr)
    print("PARITY", json.dumps(par))
    if not par["pass"]:
        raise SystemExit("HARD FAIL: E1/E2 parity vs TABLES_PART2_5080")
    # ---------- E1 main results
    per_dom, per_seed, summ = [], [], []
    for (bn, st, sd, e, a, i), r in sorted(D.items()):
        for mk, ea in E1NAME.items():
            if (e, a) == ea:
                per_dom.append({"run_id": f"{bn}/{st}/s{sd}/{mk}/{i:02d}", "arm": mk, "arm_label": LABEL[mk], "benchmark": bn, "seed": sd,
                                "ood": st, "corruption": r["domain"], "domain_position": i, "sample_count": 9984, "ACC": r["acc"],
                                "AUROC": r["auroc"], "H": r["h"], "runtime_sec": "", "VRAM": "", "config_hash": "frozen_config.yaml",
                                "git_commit": GIT, "checkpoint_hash": "ViT pinned + DINO sha256 (source_reference_manifest.csv)",
                                "status": "COMPLETE", "dev_stream": bn == "imagenet_c" and st == "places365"})
    wcsv(EXP / "01_main/main_results_per_domain.csv", per_dom)
    for bn in CONF:
        for mk, ea in E1NAME.items():
            for st in ST:
                for sd in (1, 2, 3):
                    per_seed.append({"benchmark": bn, "arm": mk, "ood": st, "seed": sd, **{m.upper(): unit(D, bn, st, sd, ea, m) for m in M}})
            for st in ST + ["avg", "avg_confirmatory"]:
                sts = ST if st == "avg" else CONF[bn] if st == "avg_confirmatory" else [st]
                vals = {m: [np.mean([unit(D, bn, s, sd, ea, m) for s in sts]) for sd in (1, 2, 3)] for m in M}
                summ.append({"benchmark": bn, "arm": mk, "arm_label": LABEL[mk], "ood": st,
                             **{f"{m.upper()}_mean": float(np.mean(v)) for m, v in vals.items()},
                             **{f"{m.upper()}_sd": float(np.std(v, ddof=1)) for m, v in vals.items()}})
    wcsv(EXP / "01_main/main_results_per_seed.csv", per_seed)
    wcsv(EXP / "01_main/main_summary.csv", summ)
    # ---------- E2 factorial
    cells = ["A000", "A100", "A010", "A110", "A001", "A101", "A011", "A111"]
    fac = []
    for bn in CONF:
        for sts, tag in ((ST, "all6"), (CONF[bn], "confirmatory")):
            v = {c: {m: float(np.mean([cell(D, bn, s, ("E2", c), m) for s in sts])) for m in M} for c in cells}
            for c in cells:
                fac.append({"benchmark": bn, "streams": tag, "kind": "cell", "name": c, **{m.upper(): v[c][m] for m in M}})
            for m in M:
                g = lambda c: v[c][m]  # noqa: E731
                eff = {"F|K2=0,D=0": g("A100") - g("A000"), "F|K2=1,D=0": g("A110") - g("A010"), "F|K2=0,D=1": g("A101") - g("A001"), "F|K2=1,D=1": g("A111") - g("A011"),
                       "K2|F=0,D=0": g("A010") - g("A000"), "K2|F=1,D=0": g("A110") - g("A100"), "K2|F=0,D=1": g("A011") - g("A001"), "K2|F=1,D=1": g("A111") - g("A101"),
                       "D|F=0,K2=0": g("A001") - g("A000"), "D|F=1,K2=0": g("A101") - g("A100"), "D|F=0,K2=1": g("A011") - g("A010"), "D|F=1,K2=1": g("A111") - g("A110")}
                fk = ((g("A110") - g("A010")) - (g("A100") - g("A000")) + (g("A111") - g("A011")) - (g("A101") - g("A001"))) / 2
                fd = ((g("A101") - g("A001")) - (g("A100") - g("A000")) + (g("A111") - g("A011")) - (g("A110") - g("A010"))) / 2
                kd = ((g("A011") - g("A001")) - (g("A010") - g("A000")) + (g("A111") - g("A101")) - (g("A110") - g("A100"))) / 2
                fkd = ((g("A111") - g("A011")) - (g("A101") - g("A001"))) - ((g("A110") - g("A010")) - (g("A100") - g("A000")))
                for k_, x in {**eff, "interaction FxK2": fk, "interaction FxD": fd, "interaction K2xD": kd, "interaction FxK2xD": fkd}.items():
                    fac.append({"benchmark": bn, "streams": tag, "kind": "effect", "name": k_, "metric": m.upper(), "value": x})
    wcsv(EXP / "02_factorial/factorial_ablation.csv", fac)
    # ---------- E4 population / E11 / E12 / E9 summaries (per benchmark, stream means over seeds)
    def table(exp, path, extra=()):
        out = []
        arms = sorted({a for (b, s, d, e, a, i) in D if e == exp})
        for bn in CONF:
            for a in arms:
                for st in ST + ["avg", "avg_confirmatory"]:
                    sts = ST if st == "avg" else CONF[bn] if st == "avg_confirmatory" else [st]
                    r = {"benchmark": bn, "arm": a, "ood": st, **{m.upper(): float(np.mean([cell(D, bn, s, (exp, a), m) for s in sts])) for m in M}}
                    for x in extra:
                        vv = [r_[x] for s_ in sts for sd_ in (1, 2, 3) for r_ in UG.get((bn, s_, sd_, exp, a), []) if x in r_]
                        r[x] = float(np.nanmean(vv)) if vv else ""
                    out.append(r)
        wcsv(path, out)
        return out
    table("E4", EXP / "04_population/population_ablation.csv", ("n_eff", "fallback_batches", "contamination"))
    table("E11", EXP / "11_calibration/calibration_alternatives.csv")
    table("E12", EXP / "12_fusion/fusion_ablation.csv", ("only_vit", "only_dino", "both", "neither", "fused_when_only_vit", "fused_when_only_dino"))
    table("E9", EXP / "09_sensitivity/parameter_sensitivity.csv")
    # ---------- E6 mechanism (per domain + pair transitions)
    mech = []
    for g in diag:
        r = {k: v for k, v in g.items() if not isinstance(v, dict)}
        for nm in ("pairs_F_to_FK2", "pairs_DOCO_to_DOCOK2"):
            for k, v in g[nm].items():
                r[f"{nm}_{k}"] = v
            r[f"{nm}_net_frac"] = (g[nm]["WC"] - g[nm]["CW"]) / g[nm]["pairs"]
        mech.append(r)
    wcsv(EXP / "06_mechanistic/mechanism_diagnostics.csv", mech)
    # E6D correlation (descriptive): per domain mu_mix - mu_known vs dAUROC, dACC
    e6d = {}
    for bn in CONF:
        x = np.array([g["mu_mix_minus_mu_known"] for g in diag if g["benchmark"] == bn])
        for t in ("dauroc", "dacc"):
            yv = np.array([g[t] for g in diag if g["benchmark"] == bn])
            e6d[f"{bn}|corr(mu_mix-mu_known,{t})"] = float(np.corrcoef(x, yv)[0, 1])
    # ---------- E7 dataset breakdown (IN-C 15x6 and LAION 6x6 of M5-M4 and M2-M1)
    brk = []
    for bn in CONF:
        for comp in (("M5", "M4"), ("M2", "M1")):
            for st in ST:
                for i in range(15 if bn == "imagenet_c" else 6):
                    a = [D.get((bn, st, sd) + E1NAME[comp[0]] + (i,)) for sd in (1, 2, 3)]
                    b = [D.get((bn, st, sd) + E1NAME[comp[1]] + (i,)) for sd in (1, 2, 3)]
                    if None in a + b:
                        continue
                    brk.append({"benchmark": bn, "comparison": f"{comp[0]}-{comp[1]}", "ood": st, "domain_position": i, "corruption": a[0]["domain"],
                                "group": GROUP.get(a[0]["domain"], "laion"), **{f"d{m.upper()}": float(np.mean([x[m] - y[m] for x, y in zip(a, b)])) for m in M}})
    wcsv(EXP / "07_dataset/ood_corruption_breakdown.csv", brk)
    fails = {}
    for bn in CONF:
        c = sorted([r for r in brk if r["benchmark"] == bn and r["comparison"] == "M5-M4"], key=lambda r: r["dH"])
        fails[bn] = {"worst3": [(r["corruption"], r["ood"], round(r["dH"], 3)) for r in c[:3]],
                     "best3": [(r["corruption"], r["ood"], round(r["dH"], 3)) for r in c[-3:][::-1]]}
    # ---------- statistics: primary family (H3 added after E3)
    tests = []
    fam = {}
    for bn, tag in (("imagenet_c", "IN-C"), ("laion_c", "LAION")):
        for hid, a, b in ((f"H1{'a' if bn == 'imagenet_c' else 'b'}", "M2", "M1"), (f"H1{'c' if bn == 'imagenet_c' else 'd'}", "M5", "M4")):
            r = paired(D, bn, E1NAME[a], E1NAME[b]); fam[hid] = r["p"]
            tests.append({"id": hid, "benchmark": bn, "comparison": f"{a}-{b}", "metric": "H", **r})
        for hid, a, b in (("H2a", "P2", "P1"), ("H2b", "P2", "P5")):
            r = paired(D, bn, ("E4", a), ("E4", b)); key = f"{hid}|{tag}"; fam[key] = r["p"]
            tests.append({"id": key, "benchmark": bn, "comparison": f"{a}-{b}", "metric": "H", **r})
        units = {}
        for st in CONF[bn]:
            units[st] = [float(np.mean([(g["pairs_F_to_FK2"]["WC"] - g["pairs_F_to_FK2"]["CW"]) / g["pairs_F_to_FK2"]["pairs"]
                                        for g in diag if g["benchmark"] == bn and g["stream"] == st and g["seed"] == sd])) for sd in (1, 2, 3)]
        r = boot(units); key = f"H4{'a' if bn == 'imagenet_c' else 'b'}"; fam[key] = r["p"]
        tests.append({"id": key, "benchmark": bn, "comparison": "K2 pair net fraction (WC-CW)/pairs, F->F+K2", "metric": "pairs", **r})
        r = paired(D, bn, E1NAME["M5"], E1NAME["M7"]); key = f"H5{'a' if bn == 'imagenet_c' else 'b'}"; fam[key] = r["p"]
        r["noninferior_margin"] = -0.50; r["noninferior"] = r["ci_lo"] > -0.50
        tests.append({"id": key, "benchmark": bn, "comparison": "M5-M7", "metric": "H", **r})
        for a, b in (("M5", "M7"), ("M7", "M6"), ("M2", "M1"), ("M5", "M4")):
            for m in ("acc", "auroc"):
                r = paired(D, bn, E1NAME[a], E1NAME[b], m)
                tests.append({"id": "secondary", "benchmark": bn, "comparison": f"{a}-{b}", "metric": m.upper(), **r})
    # ---------- H3 (E3, amendment A2-2): persistent@s*_p - reset@s*_r, F alone and PACE config, IN-C 5 test streams x 3 seeds
    h3 = h3_units()
    if h3 is not None:
        e3rows, sel = h3
        wcsv(EXP / "03_optimizer/e3_test_per_domain.csv", e3rows)
        for cfg in ("F", "PACE"):
            for m in M:
                units = {}
                for st in CONF["imagenet_c"]:
                    units[st] = [float(np.mean([r[f"{cfg}|{m}"] for r in e3rows if r["stream"] == st and r["seed"] == sd and r["arm"] == sel["arm_persistent"]]))
                                 - float(np.mean([r[f"{cfg}|{m}"] for r in e3rows if r["stream"] == st and r["seed"] == sd and r["arm"] == sel["arm_reset"]]))
                                 for sd in (1, 2, 3)]
                r = boot(units)
                d = np.concatenate(list(units.values()))
                r.update(wins=int((d > 0).sum()), losses=int((d < 0).sum()), ties=int((d == 0).sum()))
                cmp_ = f"{sel['arm_persistent']}-{sel['arm_reset']} ({cfg})"
                if cfg == "F" and m == "h":
                    fam["H3"] = r["p"]
                    r["rule"] = "mean >= +0.50 and CI_lo > 0"; r["supported"] = bool(r["mean"] >= 0.50 and r["ci_lo"] > 0)
                    tests.append({"id": "H3", "benchmark": "imagenet_c", "comparison": cmp_, "metric": "H", **r})
                else:
                    tests.append({"id": "secondary", "benchmark": "imagenet_c", "comparison": cmp_, "metric": m.upper(), **r})
    full = "H3" in fam
    wjson(EXP / "paper_outputs/stats_family_partial.json" if not full else EXP / "paper_outputs/stats_family.json",
          {"family_p": fam, "note": "Holm over the full primary family" if full else "H3 (E3) added after the E3 test; Holm over the full family"})
    hp = holm(fam)
    for t in tests:
        if t["id"] in hp:
            t["p_holm" if full else "p_holm_partial"] = hp[t["id"]]
    for t in tests:
        if t["id"].startswith(("H1", "H2", "H4")) and "p_holm" in t:
            t["supported"] = bool(t["ci_lo"] > 0 and t["p_holm"] < 0.05)
    wcsv(EXP / ("paper_outputs/paired_statistical_tests.csv" if full else "paper_outputs/paired_statistical_tests_stage2.csv"), tests)
    # ---------- E8 B0 (idle-GPU timing of Part 2)
    eff = json.loads((REPO / "research_integration/port_5080/TABLES_PART2_5080.json").read_text())["efficiency"]
    be = []
    for name, v in eff["systems"].items():
        be.append({"variant": "B0 native", "system": name, "s_per_domain": v["s_per_domain"], "rel_doco": v["rel_doco"], "vram_seq_gib": v["vram_seq"],
                   "vram_par_gib": v["vram_par"], "source": "TABLES_PART2_5080 efficiency (idle GPU)"})
    for name, v in eff["components"].items():
        be.append({"variant": "B0 component", "system": name, "s_per_domain": v["s_per_domain"], "ms_per_img": v["ms_per_img"], "peak_gib": v["peak_gib"]})
    wcsv(EXP / "08_efficiency/branch_efficiency.csv", be)
    rep = {"parity": par, "e6d_corr": e6d, "failure_cases_M5-M4": fails,
           "key": {bn: {mk: {m: float(np.mean([cell(D, bn, s, ea, m) for s in CONF[bn]])) for m in M} for mk, ea in E1NAME.items()} for bn in CONF},
           "tests": [{k: t[k] for k in ("id", "benchmark", "comparison", "metric", "mean", "ci_lo", "ci_hi", "p") if k in t} | {k: t[k] for k in ("p_holm_partial", "p_holm", "supported", "noninferior", "wins", "losses") if k in t}
                     for t in tests if t["id"] != "secondary"]}
    wjson(EXP / "paper_outputs/stage2_summary.json", rep)
    print(json.dumps(rep, indent=1, default=float)[:6000])


if __name__ == "__main__":
    main()
