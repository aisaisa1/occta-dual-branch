"""GEO-T1 frozen analysis (BENCHMARK_PROTOCOL §5-6). CPU only.

A0 = verified P1 cached streams (recomputed per domain and checked against metrics.json).
GEO = GEO-FC Places365 run (reused, hash-verified) + runs/<tag>/<stream>/GEO for the five new streams.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from research_integration.geo_full_continual import geo_lib as G

HERE = Path(__file__).resolve().parent
P1 = Path(r"E:\DOCO_PREPROCESSING\FULL_TABLE1_CLEAN\P1")
GEOFC = HERE.parent / "geo_full_continual" / "runs" / "main" / "GEO"
STREAMS = ("places365", "textures", "inaturalist", "sun", "ssb_hard", "ninco")
LABEL = {"places365": "Places", "textures": "Texture", "inaturalist": "iNatur.", "sun": "SUN", "ssb_hard": "SSB-H.", "ninco": "NINCO"}
PAPER = {"Places": (61.8, 80.6), "Texture": (61.0, 84.6), "iNatur.": (61.4, 95.7), "SUN": (61.5, 92.2), "SSB-H.": (61.9, 65.9),
         "NINCO": (61.5, 77.4), "Avg": (61.5, 82.7), "H": 70.1}  # DOCO_PROTOCOL_AUDIT.md line 69 (CVPR 2026 Table 1)
KEYS = ("acc", "auc", "h", "fa_u", "fr_s", "purity", "admitted")


def aggregate(dom):
    """P1 Table 1 aggregation: stream value = mean of 15 domains; Avg = mean of 6 streams; H-score = mean of 90 domain H."""
    st = {s: {k: float(np.mean([r[k] for r in dom[s]])) for k in ("acc", "auc", "h")} for s in dom}
    return {"Avg ACC": 100 * float(np.mean([st[s]["acc"] for s in dom])), "Avg AUC": 100 * float(np.mean([st[s]["auc"] for s in dom])),
            "H-score": 100 * float(np.mean([r["h"] for s in dom for r in dom[s]])), "streams": st}


def a0(s, i, d):
    ddir = P1 / s / "domains" / f"{i:02d}_{d}"
    z = np.load(ddir / "samples.npz")
    m = G.domain_metrics(z["logits"].argmax(1), z["score_ent"], z["native_routing_mask"], z["labels"])
    met = json.loads((ddir / "metrics.json").read_text())
    assert abs(m["acc"] - met["acc"]) < 1e-7 and abs(m["auc"] - met["auc"]) < 1e-6, (s, d)
    return m, z["labels"]


def geo(s, i, d, tag):
    base = (GEOFC if s == "places365" else HERE / "runs" / tag / s / "GEO") / f"{i:02d}_{d}"
    if not (base / "COMPLETE.json").is_file() or not json.loads((base / "COMPLETE.json").read_text())["complete"]:
        return None, None, None
    z = np.load(base / "outputs.npz")
    m = G.domain_metrics(z["pred"], z["negent"], z["used"], z["labels"])
    own = G.domain_metrics(z["pred"], z["negent"], z["own"], z["labels"])
    b = list(csv.DictReader((base / "batches.csv").open(encoding="utf-8")))
    stats = {"swaps_per_batch": float(np.mean([int(r["K_own"]) - int(r["overlap_own"]) for r in b])),
             "mean_saved_step_norm": float(np.mean([float(r["saved_step_norm"]) for r in b if r["saved_step_norm"] not in ("", None)])),
             "final_prompt_norm": float(b[-1]["saved_prompt_norm"]), "runtime_s": json.loads((base / "metrics.json").read_text())["runtime_s"],
             "peak_gib": json.loads((base / "metrics.json").read_text())["peak_reserved_gib"]}
    return m, own, (z["labels"], stats)


def write(p, rows):
    with p.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def main(tag):
    out = HERE / "results"
    out.mkdir(exist_ok=True)
    A, Gd, traj, delta_rows, status = {}, {}, [], [], {}
    for s in STREAMS:
        A[s], Gd[s] = [], []
        cum = 0.0
        ok = True
        for i, d in enumerate(G.DOMAINS):
            ma, la = a0(s, i, d)
            mg, own, extra = geo(s, i, d, tag)
            A[s].append(ma)
            if mg is None:
                ok = False
                continue
            assert np.array_equal(la, extra[0]), (s, d)
            Gd[s].append(mg)
            cum += 100 * (mg["h"] - ma["h"])
            traj.append({"stream": s, "position": i, "domain": d, **{f"A0_{k}": (100 * ma[k] if k != "admitted" else ma[k]) for k in KEYS},
                         **{f"GEO_{k}": (100 * mg[k] if k != "admitted" else mg[k]) for k in KEYS},
                         **{f"GEO_own_{k}": (100 * own[k] if k != "admitted" else own[k]) for k in ("fa_u", "fr_s", "purity", "admitted")},
                         "dH": 100 * (mg["h"] - ma["h"]), "accumulated_dH_sum": cum, "running_mean_dH": cum / (i + 1), **extra[1]})
        status[s] = "COMPLETE" if ok and len(Gd[s]) == 15 else f"INCOMPLETE ({len(Gd[s])}/15)"
        if status[s] == "COMPLETE":
            dd = {G.DOMAINS[j]: {"h": 100 * (Gd[s][j]["h"] - A[s][j]["h"])} for j in range(15)}
            mac = {k: float(np.mean([100 * (Gd[s][j][k] - A[s][j][k]) for j in range(15)])) for k in ("acc", "auc", "h", "fa_u", "fr_s", "purity")}
            v, crit = G.decide(dd, mac)
            delta_rows.append({"stream": s, **{f"A0_{k}": float(np.mean([100 * r[k] for r in A[s]])) for k in ("acc", "auc", "h", "fa_u", "fr_s", "purity")},
                               **{f"GEO_{k}": float(np.mean([100 * r[k] for r in Gd[s]])) for k in ("acc", "auc", "h", "fa_u", "fr_s", "purity")},
                               **{f"d_{k}": mac[k] for k in mac},
                               "H_pos_domains": sum(Gd[s][j]["h"] > A[s][j]["h"] for j in range(15)),
                               "AUROC_pos_domains": sum(Gd[s][j]["auc"] > A[s][j]["auc"] for j in range(15)),
                               "ACC_pos_domains": sum(Gd[s][j]["acc"] > A[s][j]["acc"] for j in range(15)),
                               "first7_dH": float(np.mean([100 * (Gd[s][j]["h"] - A[s][j]["h"]) for j in range(7)])),
                               "last7_dH": float(np.mean([100 * (Gd[s][j]["h"] - A[s][j]["h"]) for j in range(8, 15)])),
                               "supplementary_frozen_GEOFC_rule": v, "acc_for_auroc_trade_flag": crit["acc_for_auroc_trade_flag"]})
    write(out / "CONTINUAL_TRAJECTORY.csv", traj)
    write(out / "STREAM_DELTA_TABLE.csv", delta_rows)
    complete = all(v == "COMPLETE" for v in status.values())
    aggA = aggregate(A)
    aggG = aggregate(Gd) if complete else None
    rows = []
    paper = {"Method": "DOCO (CVPR 2026)"}
    for s in STREAMS:
        paper[f"{LABEL[s]} ACC"], paper[f"{LABEL[s]} AUC"] = PAPER[LABEL[s]]
    paper.update({"Avg ACC": PAPER["Avg"][0], "Avg AUC": PAPER["Avg"][1], "H-score": PAPER["H"], "Paper H rank": "N/A",
                  "Gap vs DOCO H (pp)": "N/A", "M1 ΔACC vs A1 (pp)": "N/A", "Source/status": "PAPER (DOCO_PROTOCOL_AUDIT.md; not recomputed)",
                  "Comparability note": "paper AUC uses the energy score; the local rows use entropy AUC (established P1 evaluation); original preprocessing, not P1"})
    rows.append(paper)
    for name, agg, st, src in (("DOCO + P1", aggA, aggA["streams"], "LOCAL REPRODUCTION (cached P1, verified)"),
                               ("DOCO + P1 + GEO_K", aggG, aggG["streams"] if aggG else None, "LOCAL EXPERIMENT (one seed)")):
        r = {"Method": name}
        for s in STREAMS:
            if st and s in st:
                r[f"{LABEL[s]} ACC"], r[f"{LABEL[s]} AUC"] = round(100 * st[s]["acc"], 2), round(100 * st[s]["auc"], 2)
            else:
                r[f"{LABEL[s]} ACC"] = r[f"{LABEL[s]} AUC"] = "NA"
        r.update({"Avg ACC": round(agg["Avg ACC"], 2) if agg else "NA", "Avg AUC": round(agg["Avg AUC"], 2) if agg else "NA",
                  "H-score": round(agg["H-score"], 2) if agg else "NA", "Paper H rank": "N/A",
                  "Gap vs DOCO H (pp)": round(agg["H-score"] - aggA["H-score"], 2) if agg else "NA", "M1 ΔACC vs A1 (pp)": "N/A",
                  "Source/status": src if (agg is not None) else "INCOMPLETE",
                  "Comparability note": "identical P1 stream, checkpoint, seed and entropy-AUC evaluation; Gap is vs the DOCO + P1 row"})
        rows.append(r)
    write(out / "MASTER_TABLE1.csv", rows)
    cols = list(rows[0])
    md = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)] + ["| " + " | ".join(str(r[c]) for c in cols) + " |" for r in rows]
    (out / "MASTER_TABLE1.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    pooled = {}
    dec = {"status": status, "A0": {k: aggA[k] for k in ("Avg ACC", "Avg AUC", "H-score")},
           "GEO": {k: aggG[k] for k in ("Avg ACC", "Avg AUC", "H-score")} if aggG else None,
           "delta": {k: aggG[k] - aggA[k] for k in ("Avg ACC", "Avg AUC", "H-score")} if aggG else None,
           "per_stream": delta_rows}
    if complete:
        dec["six_stream_mean_dFA_U"] = float(np.mean([r["d_fa_u"] for r in delta_rows]))
        dec["six_stream_mean_dpurity"] = float(np.mean([r["d_purity"] for r in delta_rows]))
        dec["streams_dH_pos"] = sum(r["d_h"] > 0 for r in delta_rows)
        dec["streams_dAUROC_pos"] = sum(r["d_auc"] > 0 for r in delta_rows)
        dec["streams_dACC_pos"] = sum(r["d_acc"] > 0 for r in delta_rows)
        dec["domains_dH_pos_of_90"] = sum(r["H_pos_domains"] for r in delta_rows)
        dec["domains_dAUROC_pos_of_90"] = sum(r["AUROC_pos_domains"] for r in delta_rows)
        dec["domains_dACC_pos_of_90"] = sum(r["ACC_pos_domains"] for r in delta_rows)
    (out / "TABLE1_DECISION.json").write_text(json.dumps(dec, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in dec.items() if k != "per_stream"}, indent=1))
    for r in delta_rows:
        print({k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="main")
    main(ap.parse_args().tag)
