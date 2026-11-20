"""Stage C of PROTOCOL_PARITY_5080: 5080 harness runs vs 3060 reference (per arm, metrics.json acc/auc). CPU only.

  python -B -m research_integration.port_5080.compare_runs --runs $VRDD_WORK_ROOT/DOCO_SM/runs/main/places365 --arms PO_LR PO_LR_ALL
Exit 0 = PASS (all arms), 2 = FAIL, 3 = incomplete.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REF = Path(__file__).resolve().parent.parent / "strong_method/reference_3060/sm_main_places365"
TOL = {"acc_domain_pp": 0.30, "acc_mean_abs_pp": 0.15, "auc_mean_abs_pp": 0.30}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--arms", nargs="+", default=["PO_LR", "PO_LR_ALL"])
    a = ap.parse_args(argv)
    verdicts = {}
    for arm in a.arms:
        d_acc, d_auc = [], []
        for ref in sorted((REF / arm).iterdir()):
            f = Path(a.runs) / arm / ref.name / "metrics.json"
            if not f.is_file():
                break
            m5, m3 = json.loads(f.read_text()), json.loads((ref / "metrics.json").read_text())
            d_acc.append(100 * (m5["acc"] - m3["acc"])); d_auc.append(100 * (m5["auc"] - m3["auc"]))
            print(f"{arm:10s} {ref.name:22s} ACC {100*m3['acc']:6.2f}->{100*m5['acc']:6.2f} ({d_acc[-1]:+.2f})  "
                  f"AUC {100*m3['auc']:6.2f}->{100*m5['auc']:6.2f} ({d_auc[-1]:+.2f})")
        if len(d_acc) < 15:
            verdicts[arm] = f"INCOMPLETE ({len(d_acc)}/15)"; continue
        A, U = np.abs(d_acc), np.abs(d_auc)
        ok = A.max() <= TOL["acc_domain_pp"] and A.mean() <= TOL["acc_mean_abs_pp"] and U.mean() <= TOL["auc_mean_abs_pp"]
        verdicts[arm] = {"verdict": "PASS" if ok else "FAIL", "max_abs_d_acc": float(A.max()),
                         "mean_abs_d_acc": float(A.mean()), "mean_abs_d_auc": float(U.mean())}
    print(json.dumps(verdicts, indent=1))
    if any(isinstance(v, str) for v in verdicts.values()):
        return 3
    return 0 if all(v["verdict"] == "PASS" for v in verdicts.values()) else 2


if __name__ == "__main__":
    sys.exit(main())
