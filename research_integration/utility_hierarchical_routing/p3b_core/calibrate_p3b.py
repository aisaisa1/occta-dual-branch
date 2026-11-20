"""Source-only calibration constants for P3b (no target data).

support_q05 : 5th percentile of source-calibration KNN support (10k calibration vs 20k disjoint pool)
tau_*       : alpha=.05 split-CP thresholds for HIER / SHUF / FLAT (from 10k source calibration)
flat_tol    : flat set-size bound whose source eligibility rate best matches HIER (k* <= H_TOL)
group3      : per leaf, the smallest-id WordNet ancestor at exactly 3 upward hops (else the farthest available)
"""
import csv
import json
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file

from research_integration.utility_hierarchical_routing.phase1_tolerance import run_phase1 as P
from research_integration.utility_hierarchical_routing.p3b_core.admission_rules import H_TOL

HERE = Path(__file__).resolve().parent
POOL = Path(r"D:\audit\visual_cluster_audit\embeddings\native_source_prototype.npy")
POOL_SHA = "90bec09fa7f633e43a06c2f2483f68197a2a80e4b4840d25df5c94e4ecd5c640"


def knn_support(feats, pool, k=10):
    f = feats / np.linalg.norm(feats, axis=1, keepdims=True)
    out = []
    for i in range(0, len(f), 1000):
        sims = f[i:i + 1000] @ pool.T
        out.append(np.sort(sims, 1)[:, -k:].mean(1))
    return np.concatenate(out)


def main():
    assert P.sha(P.CAL) == P.CAL_SHA and P.sha(POOL) == POOL_SHA and P.sha(P.CKPT) == P.CKPT_SHA
    wn = json.loads(P.WN.read_text(encoding="utf-8"))
    anc = [{int(k): int(v) for k, v in a.items()} for a in wn["ancestors"]]
    L = P.level_matrix(anc)
    perm = np.random.default_rng(P.SHUFFLE_SEED).permutation(1000)
    L_shuf = P.level_matrix([anc[perm[i]] for i in range(1000)])
    kmax = int(max(L.max(), L_shuf.max()))
    head = load_file(str(P.CKPT))
    W, b = head["head.weight"].astype(np.float64), head["head.bias"].astype(np.float64)
    feats = np.load(P.CAL).astype(np.float64)
    y = np.asarray([int(r["label"]) for r in csv.DictReader(P.SEL.open(encoding="utf-8")) if r["pool"] == "calibration"])
    p = P.softmax(feats @ W.T + b)
    tau = {}
    for name, LL in (("HIER", L), ("SHUF", L_shuf)):
        s, _, _ = P.hier_scores(p, y, LL, kmax)
        tau[name] = float(P.conformal_q(s, 0.05))
    tau["FLAT"] = float(P.conformal_q(1 - p[np.arange(len(y)), y], 0.05))
    kstar, _, _ = P.hier_predict(p, L, tau["HIER"], kmax)
    hier_rate = float((kstar <= H_TOL).mean())
    flat_size = (p >= 1 - tau["FLAT"]).sum(1)
    best = min(range(1, 1001), key=lambda t: abs(float(((flat_size >= 1) & (flat_size <= t)).mean()) - hier_rate))
    pool = np.load(POOL).astype(np.float32)
    pool /= np.linalg.norm(pool, axis=1, keepdims=True)
    sup = knn_support(feats.astype(np.float32), pool)
    group3 = []
    for a in anc:
        at3 = [n for n, d in a.items() if d == H_TOL]
        group3.append(min(at3) if at3 else max(a, key=lambda n: (a[n], -n)))
    np.save(HERE / "L.npy", L)
    np.save(HERE / "L_shuf.npy", L_shuf)
    np.save(HERE / "group3.npy", np.asarray(group3))
    cal = {"support_q05": float(np.quantile(sup, 0.05)), "support_source_median": float(np.median(sup)),
           "tau": tau, "kmax": kmax, "H_TOL": H_TOL, "hier_source_eligibility": hier_rate, "flat_tol": int(best),
           "flat_source_eligibility": float(((flat_size >= 1) & (flat_size <= best)).mean()),
           "shuf_source_eligibility": float((P.hier_predict(p, L_shuf, tau["SHUF"], kmax)[0] <= H_TOL).mean()),
           "n_groups3": len(set(group3)), "pool_sha256": POOL_SHA, "calibration_sha256": P.CAL_SHA,
           "checkpoint_sha256": P.CKPT_SHA, "shuffle_seed": P.SHUFFLE_SEED, "uses_target_data": False}
    (HERE / "source_calibration.json").write_text(json.dumps(cal, indent=2), encoding="utf-8")
    print(json.dumps(cal, indent=2))


if __name__ == "__main__":
    main()
