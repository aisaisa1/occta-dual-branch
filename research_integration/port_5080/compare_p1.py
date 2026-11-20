"""Cross-machine parity: 5080 P1 cache vs the 3060 P1 cache (metrics + per-sample outputs). CPU only.

  python -B -m research_integration.port_5080.compare_p1 --stream places365 --p1-root /path/P1CACHE/P1 [--out report.json]

Tolerances are frozen in strong_method/PROTOCOL_PARITY_5080.md. Exit code 0 = PASS, 2 = FAIL, 3 = incomplete.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REF = HERE.parent / "strong_method/reference_3060/P1"
CORR = ["gaussian_noise", "shot_noise", "impulse_noise", "defocus_blur", "glass_blur", "motion_blur", "zoom_blur", "snow",
        "frost", "fog", "brightness", "contrast", "elastic_transform", "pixelate", "jpeg_compression"]
TOL = {"acc_domain_pp": 0.30, "acc_mean_abs_pp": 0.15, "auc_energy_mean_abs_pp": 0.30}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--stream", required=True)
    ap.add_argument("--p1-root", required=True)
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    lists = np.load(HERE / "p1_samples" / f"{a.stream}.npz", allow_pickle=False)
    rows = []
    for i, c in enumerate(CORR):
        k = f"{i:02d}_{c}"
        d = Path(a.p1_root) / a.stream / "domains" / k
        if not (d / "metrics.json").is_file():
            break
        m5 = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
        m3 = json.loads((REF / a.stream / "domains" / k / "metrics.json").read_text(encoding="utf-8"))
        with np.load(d / "samples.npz", allow_pickle=False) as z:
            if z["paths"].tolist() != lists[f"{k}__paths"].tolist():
                raise SystemExit(f"{k}: sample order differs from the 3060 list")
            pred5, mask5, e5 = z["preds"], z["native_routing_mask"].astype(bool), z["score_energy"]
        pred3, mask3, e3 = lists[f"{k}__preds"], lists[f"{k}__native_routing_mask"].astype(bool), lists[f"{k}__score_energy"]
        rows.append({"domain": k,
                     "acc_3060": 100 * m3["acc"], "acc_5080": 100 * m5["acc"], "d_acc_pp": 100 * (m5["acc"] - m3["acc"]),
                     "auc_energy_3060": 100 * m3["auc_energy"], "auc_energy_5080": 100 * m5["auc_energy"],
                     "d_auc_energy_pp": 100 * (m5["auc_energy"] - m3["auc_energy"]),
                     "pred_agree": float((pred5 == pred3).mean()), "route_agree": float((mask5 == mask3).mean()),
                     "energy_max_abs_diff": float(np.abs(e5 - e3).max()),
                     "logits_bitwise_equal_3060": m5.get("logits_sha256") == m3.get("logits_sha256")})
    init = {}
    f5 = Path(a.p1_root) / a.stream / "INITIAL_STATE.json"
    if f5.is_file():
        c5 = json.loads(f5.read_text(encoding="utf-8")).get("runtime_contract", {})
        c3 = json.loads((HERE / "p1_samples" / f"{a.stream}_INITIAL_STATE.json").read_text(encoding="utf-8")).get("runtime_contract", {})
        init = {k: c5.get(k) == c3.get(k) for k in sorted(set(c3) | set(c5)) if k.endswith("hash") or k.endswith("sha256")}
        print("INITIAL_STATE runtime_contract hash fields equal to 3060:", json.dumps(init))
    if not rows:
        print("no 5080 domains found"); return 3
    d_acc = np.array([r["d_acc_pp"] for r in rows]); d_auc = np.array([r["d_auc_energy_pp"] for r in rows])
    checks = {"acc_domain_pp": float(np.abs(d_acc).max()) <= TOL["acc_domain_pp"],
              "acc_mean_abs_pp": float(np.abs(d_acc).mean()) <= TOL["acc_mean_abs_pp"],
              "auc_energy_mean_abs_pp": float(np.abs(d_auc).mean()) <= TOL["auc_energy_mean_abs_pp"]}
    complete = len(rows) == 15
    verdict = "PASS" if (complete and all(checks.values())) else ("FAIL" if not all(checks.values()) else "INCOMPLETE")
    rep = {"stream": a.stream, "domains": len(rows), "tolerance": TOL, "checks": checks, "verdict": verdict,
           "max_abs_d_acc_pp": float(np.abs(d_acc).max()), "mean_abs_d_acc_pp": float(np.abs(d_acc).mean()),
           "mean_abs_d_auc_energy_pp": float(np.abs(d_auc).mean()), "initial_state_equal": init, "rows": rows}
    for r in rows:
        print(f"{r['domain']:22s} ACC {r['acc_3060']:6.2f}->{r['acc_5080']:6.2f} ({r['d_acc_pp']:+.2f})  "
              f"AUCe {r['auc_energy_3060']:6.2f}->{r['auc_energy_5080']:6.2f} ({r['d_auc_energy_pp']:+.2f})  "
              f"pred {r['pred_agree']:.4f} route {r['route_agree']:.4f} bitwise {r['logits_bitwise_equal_3060']}")
    print(json.dumps({k: rep[k] for k in ("verdict", "checks", "max_abs_d_acc_pp", "mean_abs_d_acc_pp", "mean_abs_d_auc_energy_pp")}))
    if a.out:
        Path(a.out).write_text(json.dumps(rep, indent=1), encoding="utf-8")
    return {"PASS": 0, "FAIL": 2, "INCOMPLETE": 3}[verdict]


if __name__ == "__main__":
    sys.exit(main())
