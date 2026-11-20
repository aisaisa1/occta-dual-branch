"""MN-POOL frozen analysis (PROTOCOL.md §5). CPU only. Places365, 15 domains."""
import json
from pathlib import Path

import numpy as np

from research_integration.geo_full_continual import geo_lib as G

HERE = Path(__file__).resolve().parent
TAU = G.TAU
ARMS = ("A0", "ADD_RAND", "POOL_FRESH")  # amendment M1: decision applies to POOL_FRESH
RUNS = Path("E:/DOCO_MN/runs")


def load(arm, tag="main"):
    out = []
    for i, d in enumerate(G.DOMAINS):
        p = RUNS / tag / "places365" / arm / f"{i:02d}_{d}" / "metrics.json"
        if not p.is_file():
            return None
        out.append(json.loads(p.read_text()))
    return out


def mean_delta(x, y, k):
    return float(np.mean([100 * (a[k] - b[k]) for a, b in zip(x, y)]))


def main():
    D = {a: load(a) for a in ARMS}
    if any(v is None for v in D.values()):
        res = {"status": "INCOMPLETE", "complete": {a: v is not None for a, v in D.items()}}
    else:
        keys = ("acc", "auc", "h", "acc_post_all", "auc_post_all", "h_post_all", "acc_pre_all", "auc_pre_all", "h_pre_all")
        macro = {a: {k: 100 * float(np.mean([r[k] for r in D[a]])) for k in keys + ("fa_u", "fr_s", "purity")} for a in ARMS}
        dl = {f"{a}-A0": {k: mean_delta(D[a], D["A0"], k) for k in keys} for a in ("ADD_RAND", "POOL_FRESH")}
        p = dl["POOL_FRESH-A0"]
        n_pos = sum(x["h"] > y["h"] for x, y in zip(D["POOL_FRESH"], D["A0"]))
        verdict = "POOL_FRESH SUPPORTED (Places365 DEV)" if (p["h"] >= TAU and n_pos >= 10 and p["auc"] >= -TAU) else \
            ("POOL_FRESH NOT SUPPORTED" if p["h"] <= 0 else "INCONCLUSIVE")
        ar = dl["ADD_RAND-A0"]
        r = ar["auc_post_all"] / ar["auc"] if ar["auc"] > 0 else float("nan")
        path = "STATE-DOMINANT" if r >= 0.5 else ("PATH-DOMINANT" if r <= 0.25 else "MIXED")
        res = {"status": "COMPLETE", "macro": macro, "delta": dl, "POOL_H_pos_domains": n_pos, "verdict": verdict,
               "ADD_RAND_auroc_state_ratio": r, "ADD_RAND_auroc_attribution": path,
               "predictions": {"POOL_ACC_not_below_A0": p["acc"] >= 0, "POOL_same_state_AUROC_not_below_A0": p["auc_post_all"] >= 0},
               "A0_dual_scoring_parity_gate": "per-batch bitwise P1 enforced in run_mn.py", "tau_pp": TAU}
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / "POOL_DECISION.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
