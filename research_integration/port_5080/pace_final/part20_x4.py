"""PART 20 X4 (CPU): energy distributions and known-unknown pair transitions per near/far (PREREG C.4).
Populations on F (PO_LR, DINOv2 off): P0 (no K2), P2 (routed-known), P1 (all-target), P7 (true-unknown oracle, diagnostic);
fused: F+DINOv2 vs PACE full (score = RunningZ(lse ViT) + RunningZ(lse DINO), tables_part2). IN-C + LAION-C int 3, seeds 1-3.
Metrics per (benchmark, group, population): quantiles 10/50/90 of known and unknown energy, Bhattacharyya overlap on a shared
100-bin histogram, mean per-domain AUROC; pair transitions (posthoc.pair_transitions, per domain, summed) for P0->P2, P0->P1,
P0->P7 and F+DINOv2->PACE.
  python -B -m research_integration.port_5080.pace_final.part20_x4 [--jobs 8]
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from research_integration.port_5080.pace_final import part20_k2x as X

OUT = X.MIR / "20_part20"
POPS = ("P0", "P2", "P1", "P7", "F+DINOv2", "PACE")
PAIRS = (("P0", "P2"), ("P0", "P1"), ("P0", "P7"), ("F+DINOv2", "PACE"))


def worker(job):
    bn, st, sd = job
    K = {p: X.K2X() for p in ("P2", "P1", "P7", "PACE")}
    zF, zP = X.Fuse(), X.Fuse()
    E = {p: [] for p in POPS}; KN = []; au = {p: [] for p in POPS}; pt = {f"{a}->{b}": {} for a, b in PAIRS}
    for k in X.keys(bn):
        d = X.load(bn, st, sd, k, ("L1", "Ld"))
        y = d["y"]; kn = y >= 0; nb = len(y) // 64; f = X.feat(d["L1"])
        u1 = list(d["used1"].reshape(nb, 64)); un = list((~kn).reshape(nb, 64))
        s = {"P0": X.lse(d["L1"])}
        for p, m in (("P2", u1), ("P1", None), ("P7", un)):
            s[p] = X.lse(X.to_logit(K[p](f, m, m)))
        s["F+DINOv2"] = zF(d["L1"], d["Ld"])[1]
        s["PACE"] = zP(X.to_logit(K["PACE"](f)), d["Ld"])[1]
        for p in POPS:
            E[p].append(s[p].astype(np.float32)); au[p].append(100 * X.roc_auc_score(kn, s[p]))
        KN.append(kn)
        for a, b in PAIRS:
            r = X.pair_transitions(s[a], s[b], kn)
            for kk, v in r.items():
                pt[f"{a}->{b}"][kk] = pt[f"{a}->{b}"].get(kk, 0) + v
    return {"job": job, "E": {p: np.concatenate(v) for p, v in E.items()}, "kn": np.concatenate(KN), "auroc": au, "pairs": pt}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args()
    jobs = [(bn, st, sd) for bn in ("imagenet_c", "laion_c") for st in X.ST for sd in (1, 2, 3)]
    with ProcessPoolExecutor(a.jobs) as ex:
        res = list(ex.map(worker, jobs))
    erows, prows, H = [], [], {}
    for bn in ("imagenet_c", "laion_c"):
        conf = X.CONF[bn]
        for g, sts in (("near", [s for s in conf if s in X.NEAR]), ("far", [s for s in conf if s in X.FAR])):
            R = [r for r in res if r["job"][0] == bn and r["job"][1] in sts]
            kn = np.concatenate([r["kn"] for r in R])
            for p in POPS:
                e = np.concatenate([r["E"][p] for r in R]).astype(np.float64)
                ek, eu = e[kn], e[~kn]
                edges = np.linspace(e.min(), e.max(), 101)
                hk = np.histogram(ek, edges)[0] / len(ek); hu = np.histogram(eu, edges)[0] / len(eu)
                H[(bn, g, p)] = (edges, hk, hu)
                qk, qu = np.percentile(ek, [10, 50, 90]), np.percentile(eu, [10, 50, 90])
                erows.append({"benchmark": bn, "group": g, "population": p, "n_known": int(len(ek)), "n_unknown": int(len(eu)),
                              "known_q10": qk[0], "known_q50": qk[1], "known_q90": qk[2], "unknown_q10": qu[0], "unknown_q50": qu[1], "unknown_q90": qu[2],
                              "bhattacharyya": float(np.sqrt(hk * hu).sum()),
                              "auroc_mean_domain": float(np.mean(sum([r["auroc"][p] for r in R], []))),
                              "score": "fused RunningZ(lse ViT)+RunningZ(lse DINO)" if p in ("F+DINOv2", "PACE") else "energy lse"})
            for a_, b_ in PAIRS:
                key = f"{a_}->{b_}"; t = {kk: sum(r["pairs"][key][kk] for r in R) for kk in R[0]["pairs"][key]}
                prows.append({"benchmark": bn, "group": g, "transition": key, **t, "net_fraction": (t["WC"] - t["CW"]) / t["pairs"],
                              "WC_fraction": t["WC"] / t["pairs"], "CW_fraction": t["CW"] / t["pairs"]})
    X.wcsv(OUT / "X4_energy.csv", erows); X.wcsv(OUT / "X4_pairs.csv", prows)
    figure(H)
    print("X4 done")


def figure(H):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(4, 6, figsize=(15, 9))
    for i, (bn, g) in enumerate([(b, g) for b in ("imagenet_c", "laion_c") for g in ("near", "far")]):
        for j, p in enumerate(POPS):
            edges, hk, hu = H[(bn, g, p)]; c = (edges[1:] + edges[:-1]) / 2
            a_ = ax[i, j]
            a_.fill_between(c, hk, step="mid", alpha=0.45, color="#1f77b4", label="known")
            a_.fill_between(c, hu, step="mid", alpha=0.45, color="#d62728", label="unknown")
            a_.set_title(f"{'IN-C' if bn == 'imagenet_c' else 'LAION-C'} {g} | {p}", fontsize=8); a_.tick_params(labelsize=6)
            a_.set_yticks([])
    ax[0, 0].legend(fontsize=7, frameon=False)
    fig.supxlabel("energy lse (P0-P7) / fused score (F+DINOv2, PACE)", fontsize=9)
    fig.tight_layout()
    for e in ("pdf", "png"):
        fig.savefig(OUT / f"F20_4_energy.{e}", dpi=160)


if __name__ == "__main__":
    main()
