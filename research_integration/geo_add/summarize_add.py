"""GEO-ADD frozen analysis and decision rules (PROTOCOL.md §5). CPU only.

A0  = cached P1 streams (metrics recomputed, checked against metrics.json)
GEO = GEO-FC (Places) / GEO-T1 (five streams), reused
ADD, DROP, ADD_RAND = runs/<tag>/<stream>/<ARM>
"""
import argparse
import json
from pathlib import Path

import numpy as np

from research_integration.geo_full_continual import geo_lib as G

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
P1 = Path(r"E:\DOCO_PREPROCESSING\FULL_TABLE1_CLEAN\P1")
STREAMS = ("places365", "textures", "inaturalist", "sun", "ssb_hard", "ninco")
TAU = G.TAU  # 0.5453 pp
K = ("acc", "auc", "h", "fa_u", "fr_s", "purity")


def a0(s, i, d):
    dd = P1 / s / "domains" / f"{i:02d}_{d}"
    z = np.load(dd / "samples.npz")
    m = G.domain_metrics(z["logits"].argmax(1), z["score_ent"], z["native_routing_mask"], z["labels"])
    met = json.loads((dd / "metrics.json").read_text())
    assert abs(m["acc"] - met["acc"]) < 1e-7 and abs(m["auc"] - met["auc"]) < 1e-6
    return m


def arm_dir(s, arm, tag):
    if arm == "GEO":
        return (REPO / "research_integration/geo_full_continual/runs/main/GEO") if s == "places365" else \
            (REPO / "research_integration/geo_full_table1/runs/main" / s / "GEO")
    return HERE / "runs" / tag / s / arm


def arm_domains(s, arm, tag):
    out = []
    for i, d in enumerate(G.DOMAINS):
        if arm == "A0":
            out.append(a0(s, i, d)); continue
        b = arm_dir(s, arm, tag) / f"{i:02d}_{d}"
        if not (b / "COMPLETE.json").is_file() or not json.loads((b / "COMPLETE.json").read_text())["complete"]:
            return None
        z = np.load(b / "outputs.npz")
        out.append(G.domain_metrics(z["pred"], z["negent"], z["used"], z["labels"]))
    return out


def macro(dom):
    return {k: 100 * float(np.mean([r[k] for r in dom])) for k in K}


def delta(x, y):
    return {k: float(np.mean([100 * (a[k] - b[k]) for a, b in zip(x, y)])) for k in K} | \
           {"H_pos": int(sum(a["h"] > b["h"] for a, b in zip(x, y))), "AUC_pos": int(sum(a["auc"] > b["auc"] for a, b in zip(x, y))),
            "ACC_pos": int(sum(a["acc"] > b["acc"] for a, b in zip(x, y)))}


def stage1(tag):
    s = "places365"
    D = {arm: arm_domains(s, arm, tag) for arm in ("A0", "GEO", "ADD", "DROP", "ADD_RAND")}
    if any(v is None for v in D.values()):
        return {"status": "INCOMPLETE", "complete": {a: v is not None for a, v in D.items()}}, D
    M = {a: macro(v) for a, v in D.items()}
    d = {"ADD-A0": delta(D["ADD"], D["A0"]), "GEO-A0": delta(D["GEO"], D["A0"]), "DROP-A0": delta(D["DROP"], D["A0"]),
         "ADD_RAND-A0": delta(D["ADD_RAND"], D["A0"]), "ADD-ADD_RAND": delta(D["ADD"], D["ADD_RAND"]), "ADD-GEO": delta(D["ADD"], D["GEO"])}
    a = d["ADD-A0"]
    gate = a["h"] >= TAU and a["H_pos"] >= 10 and d["ADD-ADD_RAND"]["h"] > 0 and a["auc"] >= -TAU
    verdict = "ADD SUPPORTED (Places365 DEV)" if gate else ("ADD NOT SUPPORTED" if a["h"] <= 0 else "INCONCLUSIVE")
    g = d["ADD-ADD_RAND"]["h"]
    geometry = "GEOMETRY-SPECIFIC" if g >= TAU else ("GEOMETRY-WEAK (within tau)" if g > 0 else "NO GEOMETRY ADVANTAGE (size effect or none)")
    pred = {"P1_ADD_keeps_ACC_better_than_GEO": a["acc"] > d["GEO-A0"]["acc"],
            "P2_ADD_keeps_half_GEO_AUROC_gain": a["auc"] >= 0.5 * d["GEO-A0"]["auc"],
            "P3_DROP_lowers_ACC": d["DROP-A0"]["acc"] < 0,
            "P4_DROP_AUROC_not_above_ADD": d["DROP-A0"]["auc"] <= a["auc"]}
    return {"status": "COMPLETE", "macro": M, "delta": d, "stage2_gate": bool(gate), "verdict": verdict, "geometry": geometry,
            "mechanism_predictions": pred, "tau_pp": TAU}, D


def stage2(tag):
    """Six-stream Table 1 rows for A0, GEO and ADD (P1 aggregation: Avg = mean of stream means; H = mean of 90 domain H)."""
    rows, per = {}, []
    doms = {arm: {s: arm_domains(s, arm, tag) for s in STREAMS} for arm in ("A0", "GEO", "ADD")}
    if any(v is None for v in doms["ADD"].values()):
        return {"status": "INCOMPLETE", "ADD_streams_complete": [s for s, v in doms["ADD"].items() if v is not None]}
    for arm, by in doms.items():
        st = {s: macro(by[s]) for s in STREAMS}
        rows[arm] = {"streams": st, "Avg ACC": float(np.mean([st[s]["acc"] for s in STREAMS])),
                     "Avg AUC": float(np.mean([st[s]["auc"] for s in STREAMS])),
                     "H-score": 100 * float(np.mean([r["h"] for s in STREAMS for r in by[s]]))}
    for s in STREAMS:
        per.append({"stream": s, "ADD-A0": delta(doms["ADD"][s], doms["A0"][s]), "ADD-GEO": delta(doms["ADD"][s], doms["GEO"][s])})
    dH = rows["ADD"]["H-score"] - rows["A0"]["H-score"]
    dACC = rows["ADD"]["Avg ACC"] - rows["A0"]["Avg ACC"]
    n_pos = sum(p["ADD-A0"]["h"] > 0 for p in per)
    verdict = "TABLE1 BENEFIT (one seed)" if (dH >= TAU and n_pos >= 4 and dACC >= -TAU) else \
        ("TABLE1 BENEFIT NOT SUPPORTED" if dH <= 0 else "INCONCLUSIVE")
    return {"status": "COMPLETE", "rows": rows, "per_stream": per, "dH": dH, "dAvgACC": dACC,
            "dAvgAUC": rows["ADD"]["Avg AUC"] - rows["A0"]["Avg AUC"], "streams_dH_pos": n_pos,
            "streams_dACC_pos": sum(p["ADD-A0"]["acc"] > 0 for p in per), "streams_dAUC_pos": sum(p["ADD-A0"]["auc"] > 0 for p in per),
            "domains_dH_pos_of_90": sum(p["ADD-A0"]["H_pos"] for p in per), "verdict": verdict}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="main")
    ap.add_argument("--stage", type=int, choices=(1, 2), default=1)
    t = ap.parse_args()
    (HERE / "results").mkdir(exist_ok=True)
    res = stage1(t.tag)[0] if t.stage == 1 else stage2(t.tag)
    (HERE / "results" / f"STAGE{t.stage}_DECISION.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1)[:6000])
