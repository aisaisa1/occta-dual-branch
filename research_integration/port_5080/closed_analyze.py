"""Closed-set ImageNet-C analysis (PROTOCOL_CLOSED.md, frozen H1). CPU, read-only. Run on the 5080 after closed_s123.sh.
H1 (primary): PO_LR - A0 mean ACC >= +0.5 pp over seeds 1-3, positive in >= 2/3 seeds and in >= 9/15 domains (seed mean).
A0 seed 1 = closed P1 cache (DOCO+P1); seeds 2-3 = harness A0 (tags seed2 / seed3). Other arms reported, not gated.
  python -B -m research_integration.port_5080.closed_analyze > research_integration/port_5080/CLOSED_REPORT.txt
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

W = Path(os.environ.get("VRDD_5080_ROOT", "")) / "work_closed"
P1 = Path(os.environ.get("VRDD_P1_CLOSED", str(Path(os.environ.get("VRDD_WORK_ROOT", "")) / "P1CLOSED" / "P1")))
RUNS = W / "DOCO_SM" / "runs"
ST = "places365"
TAGS = {1: "main", 2: "seed2", 3: "seed3"}


def acc(z):
    y = z["labels"]; kn = y >= 0
    return 100 * float((z["logits"].argmax(1)[kn] == y[kn]).mean())


def domains():
    return sorted(p.name for p in (P1 / ST / "domains").iterdir() if p.is_dir())


def arm_acc(arm, seed, ds):
    out = []
    for k in ds:
        if arm == "A0" and seed == 1:
            f = P1 / ST / "domains" / k / "samples.npz"
        elif arm == "Source":
            f = W / "P1CLOSED_SOURCE" / k / "outputs.npz"
        else:
            d = RUNS / TAGS[seed] / ST / arm / k
            if not (d / "COMPLETE.json").is_file():
                return None
            f = d / "outputs.npz"
        if not f.is_file():
            return None
        out.append(acc(np.load(f)))
    return np.array(out)


def main():
    ds = domains()
    assert len(ds) == 15, ds
    res = {"domains": ds, "acc": {}}
    for arm in ("Source", "A0", "A0_ALL", "PO_LR", "PO_LR_ALL"):
        for sd in ((1,) if arm == "Source" else (1, 2, 3)):
            a = arm_acc(arm, sd, ds)
            res["acc"][f"{arm}_s{sd}"] = None if a is None else [round(float(v), 3) for v in a]
    A = {sd: res["acc"].get(f"A0_s{sd}") for sd in (1, 2, 3)}
    P = {sd: res["acc"].get(f"PO_LR_s{sd}") for sd in (1, 2, 3)}
    ok = all(A[s] is not None and P[s] is not None for s in (1, 2, 3))
    summ = {}
    for arm in ("Source", "A0", "A0_ALL", "PO_LR", "PO_LR_ALL"):
        v = [np.mean(res["acc"][k]) for k in res["acc"] if k.startswith(arm + "_s") and res["acc"][k] is not None]
        summ[arm] = {"mean_acc": round(float(np.mean(v)), 3) if v else None, "n_seeds": len(v),
                     "std_seeds": round(float(np.std(v, ddof=1)), 3) if len(v) > 1 else None}
    res["summary"] = summ
    if ok:
        d_seed = [float(np.mean(np.array(P[s]) - np.array(A[s]))) for s in (1, 2, 3)]
        d_dom = np.mean([np.array(P[s]) - np.array(A[s]) for s in (1, 2, 3)], 0)
        h1 = {"mean_dacc_pp": round(float(np.mean(d_seed)), 3), "dacc_per_seed_pp": [round(x, 3) for x in d_seed],
              "seeds_positive": int(sum(x > 0 for x in d_seed)), "domains_positive": int((d_dom > 0).sum()),
              "dacc_per_domain_pp": [round(float(x), 3) for x in d_dom]}
        h1["PASS"] = bool(h1["mean_dacc_pp"] >= 0.5 and h1["seeds_positive"] >= 2 and h1["domains_positive"] >= 9)
        res["H1"] = h1
    else:
        res["H1"] = {"status": "INCOMPLETE (A0 / PO_LR missing for some seed)"}
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
