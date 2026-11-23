"""PROTOCOL_ST1 analysis (CPU). Selection rules and gates are copied from PROTOCOL_ST1.md Sections 2-4 (frozen).
  tune   : read $ST_ROOT/runs/tune/places365/*  (5-domain sub-stream) -> ST1_SELECTION.json (+ the main runs to launch)
  screen : read $ST_ROOT/runs/main/places365/*  (15 domains, configs from ST1_SELECTION.json) -> ST1_SCREEN.json
  python -B -m research_integration.shared_trunk.st_analyze tune|screen [--root R]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
import numpy as np  # noqa: E402

from research_integration.shared_trunk.run_st import CORR, metrics  # noqa: E402

TUNE_DOMAINS = [0, 3, 6, 9, 12]
TIE = 0.05
PAT = re.compile(r"^(B1|B2)_k(\d+)_lr([0-9.e-]+)_s1$")


def load(run_dir, doms):
    out = []
    for d in doms:
        p = run_dir / f"{d:02d}_{CORR[d]}"
        c = json.loads((p / "COMPLETE.json").read_text())
        if not c.get("complete"):
            raise SystemExit(f"incomplete {p}")
        z = np.load(p / "outputs.npz")
        out.append({k: z[k] for k in z.files})
    return out


def mean_metrics(parts, pred_key="logits", score_parts=None, score_key="logits"):
    ms = [metrics(p[pred_key].astype(np.float32), (score_parts[i] if score_parts else p)[score_key].astype(np.float32),
                  p["labels"]) for i, p in enumerate(parts)]
    return {k: float(np.mean([m[k] for m in ms])) for k in ms[0]}, ms


def pick(cands, key):
    """argmax of key; ties within TIE -> larger k."""
    best = max(c[key] for c in cands)
    tied = [c for c in cands if best - c[key] < TIE]
    return max(tied, key=lambda c: (c["k"], c[key]))


def tune(root):
    base = root / "runs/tune/places365"
    runs = {}
    for d in sorted(base.iterdir()):
        m = PAT.match(d.name)
        if m:
            runs[d.name] = {"arm": m[1], "k": int(m[2]), "lr": float(m[3]), "dir": d, "parts": load(d, TUNE_DOMAINS)}
    singles = []
    for name, r in runs.items():
        mm, _ = mean_metrics(r["parts"])
        r["m"] = mm
        for sc in ("ent", "energy"):
            singles.append({"run": name, "arm": r["arm"], "k": r["k"], "lr": r["lr"], "score": sc,
                            "acc": mm["acc"], "auc": mm[f"auc_{sc}"], "h": mm[f"h_{sc}"]})
    b1 = pick([s for s in singles if s["arm"] == "B1"], "h")
    b2 = pick([s for s in singles if s["arm"] == "B2" and s["score"] == "energy"], "h")
    bbest = pick(singles, "h")
    pairs = []
    for k in sorted({r["k"] for r in runs.values()}):
        c = [s for s in singles if s["arm"] == "B1" and s["k"] == k and s["score"] == "energy"]
        dd = [s for s in singles if s["arm"] == "B2" and s["k"] == k and s["score"] == "energy"]
        if not c or not dd:
            continue
        cc = max(c, key=lambda s: s["acc"]); dq = max(dd, key=lambda s: s["auc"])
        mm, _ = mean_metrics(runs[cc["run"]]["parts"], score_parts=runs[dq["run"]]["parts"])
        pairs.append({"k": k, "lr_c": cc["lr"], "lr_d": dq["lr"], "c_run": cc["run"], "d_run": dq["run"],
                      "acc": mm["acc"], "auc": mm["auc_energy"], "h": mm["h_energy"]})
    s = pick(pairs, "h")
    sel = {"protocol": "PROTOCOL_ST1.md", "tune_domains": TUNE_DOMAINS, "singles": singles, "pairs": pairs,
           "B1": b1, "B2": b2, "B_best": bbest, "S": s,
           "main_runs": sorted({"B0 --k 24 --lr 0", f"B1 --k {b1['k']} --lr {b1['lr']:g}",
                                f"{bbest['arm']} --k {bbest['k']} --lr {bbest['lr']:g}",
                                f"B1 --k {s['k']} --lr {s['lr_c']:g}", f"B2 --k {s['k']} --lr {s['lr_d']:g}",
                                f"S --k {s['k']} --lr {s['lr_c']:g} --lr-d {s['lr_d']:g}"})}
    (root / "ST1_SELECTION.json").write_text(json.dumps(sel, indent=1))
    print(json.dumps({k: sel[k] for k in ("B1", "B2", "B_best", "S", "main_runs")}, indent=1))


def screen(root):
    sel = json.loads((root / "ST1_SELECTION.json").read_text())
    base = root / "runs/main/places365"
    doms = list(range(15))
    s = sel["S"]
    S_real = load(base / f"S_k{s['k']}_lc{s['lr_c']:g}_ld{s['lr_d']:g}_s1", doms)
    mS, perS = mean_metrics(S_real, score_parts=S_real, score_key="logits_d")
    def single(d):
        parts = load(base / f"{d['arm']}_k{d['k']}_lr{d['lr']:g}_s1", doms)
        mm, per = mean_metrics(parts)
        return parts, mm, per
    _, mB1, perB1 = single(sel["B1"])
    bb = sel["B_best"]; _, mBB, perBB = single(bb)
    hb = f"h_{bb['score']}"
    c_parts = load(base / f"B1_k{s['k']}_lr{s['lr_c']:g}_s1", doms)
    d_parts = load(base / f"B2_k{s['k']}_lr{s['lr_d']:g}_s1", doms)
    mA, _ = mean_metrics(c_parts, score_parts=d_parts)
    b1sc = sel["B1"]["score"]
    dom_dh = [perS[i]["h_energy"] - perBB[i][hb] for i in doms]
    gate = {"a_dH_vs_Bbest": mS["h_energy"] - mBB[hb], "b_dACC_vs_B1": mS["acc"] - mB1["acc"],
            "c_dAUROC_vs_B1": mS["auc_energy"] - mB1[f"auc_{b1sc}"], "d_min_domain_dH": min(dom_dh)}
    go = (gate["a_dH_vs_Bbest"] >= 1.0 and gate["b_dACC_vs_B1"] >= -0.3 and gate["c_dAUROC_vs_B1"] >= 1.0
          and gate["d_min_domain_dH"] >= -3.0)
    repro = {"dACC_real_minus_assembled": mS["acc"] - mA["acc"], "dAUROC": mS["auc_energy"] - mA["auc_energy"]}
    repro["within_0.3"] = abs(repro["dACC_real_minus_assembled"]) <= 0.3 and abs(repro["dAUROC"]) <= 0.3
    cost = {}
    for name in (f"S_k{s['k']}_lc{s['lr_c']:g}_ld{s['lr_d']:g}_s1", f"B1_k{s['k']}_lr{s['lr_c']:g}_s1"):
        ms = [json.loads((base / name / f"{d:02d}_{CORR[d]}" / "metrics.json").read_text()) for d in doms]
        cost[name] = {"runtime_s_mean": float(np.mean([m["runtime_s"] for m in ms])),
                      "peak_gib_max": max(m["peak_reserved_gib"] or 0 for m in ms)}
    names = list(cost)
    cost["ratio_S_over_B1"] = cost[names[0]]["runtime_s_mean"] / cost[names[1]]["runtime_s_mean"]
    cost["efficiency_claim_allowed"] = cost["ratio_S_over_B1"] <= 1.7 and cost[names[0]]["peak_gib_max"] <= 15.5
    out = {"S_real": mS, "B1": mB1, "B_best": mBB, "S_assembled": mA, "gate": gate, "GO": go,
           "reproduction": repro, "cost": cost, "per_domain_dH_vs_Bbest": dom_dh}
    (root / "ST1_SCREEN.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("gate", "GO", "reproduction", "cost")}, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("mode", choices=["tune", "screen"]); ap.add_argument("--root")
    a = ap.parse_args()
    r = Path(a.root or os.environ.get("ST_ROOT") or (Path(os.environ["VRDD_WORK_ROOT"]) / "DOCO_ST"))
    tune(r) if a.mode == "tune" else screen(r)
