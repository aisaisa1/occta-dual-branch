"""Cross-machine check for LAION-C: 5080 LAION P1 cache vs the 3060 LAION P1 cache (CPU).
GATE (PROTOCOL_PARITY_5080 amendment A2 applied to LAION, PROTOCOL_LAION amendment L4): the 5080 DOCO+P1 seed-1 mean over
the 6 domains must lie inside the 3060 seed 1-3 range +/- 1.0 for ACC and AUROC-energy (laion_ref/SANITY_3060.json).
The original per-domain tolerances (0.30 / 0.15 / 0.30 pp) are still computed but only REPORTED (A2 withdrew them: JPEG
decoding differs between Windows and Linux and DOCO adaptation is chaotic). Exit 0 = PASS, 2 = FAIL, 3 = incomplete.
  python -B -m research_integration.port_5080.laion_compare --stream places365 [--out report.json]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from research_integration.port_5080 import laion_linux as LL
from research_integration.port_5080.compare_p1 import TOL


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--stream", required=True)
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    p1, _ = LL.roots()
    lists = np.load(LL.list_path(a.stream), allow_pickle=False)
    rows = []
    for i, c in enumerate(LL.CORR):
        k = f"{i:02d}_{c}"
        d = p1 / a.stream / "domains" / k
        if not (d / "metrics.json").is_file():
            break
        m5 = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
        m3 = json.loads((LL.HERE / "laion_ref/P1" / a.stream / "domains" / k / "metrics.json").read_text(encoding="utf-8"))
        with np.load(d / "samples.npz", allow_pickle=False) as z:
            if z["paths"].tolist() != lists[f"{k}__paths"].tolist():
                raise SystemExit(f"{k}: sample order differs from the 3060 list")
            pred5, mask5 = z["preds"], z["native_routing_mask"].astype(bool)
        pred3, mask3 = lists[f"{k}__preds"], lists[f"{k}__native_routing_mask"].astype(bool)
        rows.append({"domain": k, "acc_3060": 100 * m3["acc"], "acc_5080": 100 * m5["acc"], "d_acc_pp": 100 * (m5["acc"] - m3["acc"]),
                     "auc_energy_3060": 100 * m3["auc_energy"], "auc_energy_5080": 100 * m5["auc_energy"],
                     "d_auc_energy_pp": 100 * (m5["auc_energy"] - m3["auc_energy"]),
                     "pred_agree": float((pred5 == pred3).mean()), "route_agree": float((mask5 == mask3).mean()),
                     "logits_bitwise_equal_3060": m5.get("logits_sha256") == m3.get("logits_sha256")})
    if not rows:
        print("no 5080 LAION domains found"); return 3
    d_acc = np.array([r["d_acc_pp"] for r in rows]); d_auc = np.array([r["d_auc_energy_pp"] for r in rows])
    checks = {"acc_domain_pp": float(np.abs(d_acc).max()) <= TOL["acc_domain_pp"],
              "acc_mean_abs_pp": float(np.abs(d_acc).mean()) <= TOL["acc_mean_abs_pp"],
              "auc_energy_mean_abs_pp": float(np.abs(d_auc).mean()) <= TOL["auc_energy_mean_abs_pp"]}
    san = json.loads((LL.HERE / "laion_ref" / "SANITY_3060.json").read_text())[a.stream]
    m_acc = float(np.mean([r["acc_5080"] for r in rows])); m_auc = float(np.mean([r["auc_energy_5080"] for r in rows]))
    sanity = {"acc_mean_5080": m_acc, "acc_range": san["acc_range"], "auc_energy_mean_5080": m_auc, "auc_energy_range": san["auc_energy_range"],
              "pass": san["acc_range"][0] <= m_acc <= san["acc_range"][1] and san["auc_energy_range"][0] <= m_auc <= san["auc_energy_range"][1]}
    verdict = "INCOMPLETE" if len(rows) < 6 else ("PASS" if sanity["pass"] else "FAIL")
    rep = {"stream": a.stream, "benchmark": "laion_c", "domains": len(rows), "gate": "A2 sanity range", "sanity": sanity,
           "tolerance_reported_only": TOL, "checks_reported_only": checks, "verdict": verdict,
           "max_abs_d_acc_pp": float(np.abs(d_acc).max()), "mean_abs_d_acc_pp": float(np.abs(d_acc).mean()),
           "mean_abs_d_auc_energy_pp": float(np.abs(d_auc).mean()), "rows": rows}
    for r in rows:
        print(f"{r['domain']:22s} ACC {r['acc_3060']:6.2f}->{r['acc_5080']:6.2f} ({r['d_acc_pp']:+.2f})  "
              f"AUCe {r['auc_energy_3060']:6.2f}->{r['auc_energy_5080']:6.2f} ({r['d_auc_energy_pp']:+.2f})  "
              f"pred {r['pred_agree']:.4f} route {r['route_agree']:.4f}")
    print(json.dumps({k: rep[k] for k in ("stream", "verdict", "sanity", "max_abs_d_acc_pp", "mean_abs_d_acc_pp", "mean_abs_d_auc_energy_pp")}))
    if a.out:
        Path(a.out).write_text(json.dumps(rep, indent=1), encoding="utf-8")
    return {"PASS": 0, "FAIL": 2, "INCOMPLETE": 3}[verdict]


if __name__ == "__main__":
    sys.exit(main())
