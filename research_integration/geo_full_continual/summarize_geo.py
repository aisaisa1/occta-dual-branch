"""GEO-FC frozen analysis (PROTOCOL §6). CPU. GEO from runs/<tag>/GEO; A0 = cached P1 (reused after preflight parity)."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from research_integration.geo_full_continual import geo_lib as G

HERE = Path(__file__).resolve().parent
P1 = Path(r"E:\DOCO_PREPROCESSING\FULL_TABLE1_CLEAN\P1\places365\domains")


def a0_domain(i, d):
    z = np.load(P1 / f"{i:02d}_{d}" / "samples.npz")
    return {"pred": z["logits"].argmax(1), "negent": z["score_ent"], "used": z["native_routing_mask"].astype(bool),
            "labels": z["labels"], "own": z["native_routing_mask"].astype(bool)}


def geo_domain(root, i, d):
    base = root / f"{i:02d}_{d}"
    assert json.loads((base / "COMPLETE.json").read_text())["complete"], base
    z = np.load(base / "outputs.npz")
    return {k: z[k] for k in z.files}


def write(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def main(tag):
    root = HERE / "runs" / tag / "GEO"
    out = HERE / "results"
    out.mkdir(exist_ok=True)
    dom_rows, batch_rows, traj = [], [], []
    pool = {"A0": {k: [] for k in ("pred", "negent", "labels")}, "GEO": {k: [] for k in ("pred", "negent", "labels")}}
    dd = {}
    for i, d in enumerate(G.DOMAINS):
        arms = {"A0": a0_domain(i, d), "GEO": geo_domain(root, i, d)}
        assert np.array_equal(arms["A0"]["labels"], arms["GEO"]["labels"])
        m = {a: G.domain_metrics(v["pred"], v["negent"], v["used"], v["labels"]) for a, v in arms.items()}
        own_geo = G.domain_metrics(arms["GEO"]["pred"], arms["GEO"]["negent"], arms["GEO"]["own"], arms["GEO"]["labels"])
        row = {"index": i, "domain": d, "subset": "DEV" if d in G.DEV else "VAL" if d in G.VAL else "other"}
        for a in ("A0", "GEO"):
            row.update({f"{a}_{k}": (100 * v if k in ("acc", "auc", "h", "fa_u", "fr_s", "purity") else v) for k, v in m[a].items()})
        row.update({f"GEO_own_{k}": 100 * own_geo[k] for k in ("fa_u", "fr_s", "purity")})
        row["GEO_own_admitted"] = own_geo["admitted"]
        for k in ("acc", "auc", "h", "fa_u", "fr_s", "purity"):
            row[f"d_{k}"] = row[f"GEO_{k}"] - row[f"A0_{k}"]
        row["d_admitted"] = row["GEO_admitted"] - row["A0_admitted"]
        dom_rows.append(row)
        dd[d] = {"h": row["d_h"]}
        gb = list(csv.DictReader((root / f"{i:02d}_{d}" / "batches.csv").open(encoding="utf-8")))
        for b in range(156):
            sl = slice(b * 64, (b + 1) * 64)
            r = {"index": i, "domain": d, "batch": b}
            for a, v in arms.items():
                lab = v["labels"][sl]
                k = lab >= 0
                u = v["used"][sl]
                r.update({f"{a}_acc": float((v["pred"][sl][k] == lab[k]).mean()) * 100, f"{a}_n_used": int(u.sum()),
                          f"{a}_fa_u": float(u[~k].mean()) * 100, f"{a}_fr_s": float((~u[k]).mean()) * 100,
                          f"{a}_purity": float((u & k).sum() / max(u.sum(), 1)) * 100})
            r["GEO_K_own"] = int(gb[b]["K_own"])
            r["GEO_overlap_own"] = int(gb[b]["overlap_own"])
            r["GEO_saved_step_norm"] = gb[b]["saved_step_norm"]
            r["GEO_t_s"] = float(gb[b]["t_s"])
            batch_rows.append(r)
        for a, v in arms.items():
            for k in pool[a]:
                pool[a][k].append(v[k])
        cum = {}
        for a in arms:
            pl = {k: np.concatenate(pool[a][k]) for k in pool[a]}
            cm = G.domain_metrics(pl["pred"], pl["negent"], np.ones(len(pl["labels"]), bool), pl["labels"])
            cum[a] = cm
        traj.append({"through_index": i, "through_domain": d,
                     **{f"{a}_pooled_{k}": 100 * cum[a][k] for a in cum for k in ("acc", "auc", "h")},
                     **{f"{a}_running_macro_h": float(np.mean([r[f"{a}_h"] for r in dom_rows])) for a in ("A0", "GEO")},
                     "running_macro_dH": float(np.mean([r["d_h"] for r in dom_rows]))})
    write(out / "PER_DOMAIN.csv", dom_rows)
    write(out / "PER_BATCH.csv", batch_rows)
    write(out / "CUMULATIVE_TRAJECTORY.csv", traj)
    mac = {k: float(np.mean([r[f"d_{k}"] for r in dom_rows])) for k in ("acc", "auc", "h", "fa_u", "fr_s", "purity")}
    abs_mac = {a: {k: float(np.mean([r[f"{a}_{k}"] for r in dom_rows])) for k in ("acc", "auc", "h", "fa_u", "fr_s", "purity", "admitted")}
               for a in ("A0", "GEO")}
    verdict, crit = G.decide(dd, mac)
    sub = {s: {k: float(np.mean([r[f"d_{k}"] for r in dom_rows if r["subset"] == s])) for k in ("acc", "auc", "h")} for s in ("DEV", "VAL")}
    first_last = {"first_half_dH": float(np.mean([r["d_h"] for r in dom_rows[:7]])), "second_half_dH": float(np.mean([r["d_h"] for r in dom_rows[8:]]))}
    runtime = {"GEO_runtime_s": sum(json.loads((root / f"{i:02d}_{d}" / "metrics.json").read_text())["runtime_s"] for i, d in enumerate(G.DOMAINS)),
               "A0_runtime_s_P1": sum(json.loads((P1 / f"{i:02d}_{d}" / "metrics.json").read_text())["runtime_s"] for i, d in enumerate(G.DOMAINS)),
               "GEO_peak_gib": max(json.loads((root / f"{i:02d}_{d}" / "metrics.json").read_text())["peak_reserved_gib"] for i, d in enumerate(G.DOMAINS))}
    dec = {"experiment": "GEO-FC", "verdict": verdict, "criteria": crit, "macro_delta_pp": mac, "macro_abs": abs_mac,
           "pooled_final": traj[-1], "subsets_delta_pp": sub, "halves": first_last, "runtime": runtime,
           "domains_dH_pp": {r["domain"]: r["d_h"] for r in dom_rows}}
    (out / "DECISION.json").write_text(json.dumps(dec, indent=1), encoding="utf-8")
    print(json.dumps(dec, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="main")
    main(ap.parse_args().tag)
