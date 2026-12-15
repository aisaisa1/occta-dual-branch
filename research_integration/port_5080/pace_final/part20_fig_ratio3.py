"""IJCNN figure: unknown ratio, 3 seeds. dH (pp) of K2 full batch (F+K2 all-target) and K2 routed-known vs F (no calibration),
mean +- std over seeds 1-3 of the seed-level means (5 confirmatory IN-C streams; 6-stream values in the CSV). Data: PART 20 X6
(22_ratio_seeds/X6_per_domain.csv; seed 1 rows = E5A published, gated in X6). Router precision per ratio = known share of the
samples the DOCO router admits (PO_LR `used`), read from the stored outputs. No number of X6 is changed.
Gate: r 0.50 seeds 2-3 equal 01_main (M2 = F+K2 all-target, M1 = DOCO, M5 = S2) and posthoc E4 (P0 = F, P2 = routed-known), |dH| <= 1e-6.
  python -B -m research_integration.port_5080.pace_final.part20_fig_ratio3
"""
from __future__ import annotations

import csv
import json
import sys

import numpy as np

from research_integration.port_5080 import tables_part2 as T2
from research_integration.port_5080.pace_final import part20_k2x as X
from research_integration.port_5080.pace_final import part20_x6 as X6
from research_integration.port_5080.pace_final import posthoc as PH

D = X.MIR / "22_ratio_seeds"
OUT = X.MIR / "FIGURE"
R = (0.1, 0.25, 0.5, 0.75, 0.9)
ARMS = {"F+K2 all-target": "K2 full batch", "F+K2 routed-known": "K2 routed-known"}
SETS = {"5 confirmatory": X.ST[1:], "6 streams": X.ST}


def rows():
    with open(D / "X6_per_domain.csv") as f:
        return [{**r, "ratio": float(r["ratio"]), "seed": int(r["seed"]), "domain_index": int(r["domain_index"]), "h": float(r["h"])} for r in csv.DictReader(f)]


def gate(rr):
    m = {(r["benchmark"], r["ood"], int(r["seed"]), int(r["domain_position"]), r["arm"]): float(r["H"]) for r in csv.DictReader(open(X.MIR / "01_main/main_results_per_domain.csv"))}
    amap = {"F+K2 all-target": "M2", "DOCO": "M1", "S2": "M5"}; pmap = {"F": "P0", "F+K2 routed-known": "P2"}; ph = {}
    for st in X.ST:
        for sd in (2, 3):
            for x in json.loads((PH.OUT / f"imagenet_c__{st}__s{sd}.json").read_text())["rows"]:
                if x["experiment"] == "E4":
                    ph[(st, sd, x["domain_index"], x["arm"])] = x["h"]
    dv, n = 0.0, 0
    for r in rr:
        if r["ratio"] == 0.5 and r["seed"] in (2, 3):
            if r["system"] in amap:
                ref = m[("imagenet_c", r["stream"], r["seed"], r["domain_index"], amap[r["system"]])]
            elif r["system"] in pmap:
                ref = ph[(r["stream"], r["seed"], r["domain_index"], pmap[r["system"]])]
            else:
                continue
            dv = max(dv, abs(r["h"] - ref)); n += 1
    return {"values": n, "expected": 6 * 15 * 2 * 5, "max_abs_dH": dv, "pass": dv <= 1e-6 and n == 900}


def precision(r, sd, sts):
    b = X6.bench(X6.RK[r]); kn_r, n_r, n = 0, 0, 0
    for st in sts:
        for k in X.keys("imagenet_c"):
            z = T2.load_run(b, st, sd, "PO_LR", k)
            if z is None:
                return None
            u = z["used"].astype(bool); kn = z["labels"] >= 0; kn_r += int(kn[u].sum()); n_r += int(u.sum()); n += len(u)
    return 100 * kn_r / n_r, 100 * n_r / n


def main():
    rr = rows(); g = gate(rr); OUT.mkdir(exist_ok=True); (OUT / "ratio_3seed_gate.json").write_text(json.dumps(g, indent=1) + "\n"); print(g)
    if not g["pass"]:
        sys.exit("HARD FAIL: r 0.50 seeds 2-3 != 01_main / posthoc")
    U = {}
    for r in rr:
        U.setdefault((r["ratio"], r["seed"], r["system"], r["stream"]), []).append(r["h"])
    out = []
    for sn, sts in SETS.items():
        for r in R:
            seeds = [sd for sd in (1, 2, 3) if all(len(U.get((r, sd, s, st), [])) == 15 for s in ("F", *ARMS) for st in sts)]
            pr = {sd: precision(r, sd, sts) for sd in seeds}
            for a, lab in ARMS.items():
                d = [np.mean([np.mean(U[(r, sd, a, st)]) for st in sts]) - np.mean([np.mean(U[(r, sd, "F", st)]) for st in sts]) for sd in seeds]
                out.append({"streams": sn, "ratio": r, "arm": lab, "dH_mean": float(np.mean(d)), "dH_std": float(np.std(d, ddof=1)) if len(d) > 1 else None, "n_seeds": len(d),
                            "complete": len(d) == 3, **{f"dH_seed{sd}": float(v) for sd, v in zip(seeds, d)},
                            "router_precision_mean": float(np.mean([pr[sd][0] for sd in seeds])), "router_precision_std": float(np.std([pr[sd][0] for sd in seeds], ddof=1)),
                            "route_rate_mean": float(np.mean([pr[sd][1] for sd in seeds])), "known_fraction": 100 * (1 - r)})
    X.wcsv(OUT / "ratio_3seed.csv", [{k: (round(v, 6) if isinstance(v, float) else v) for k, v in o.items()} for o in out])
    fig([o for o in out if o["streams"] == "5 confirmatory"])
    for o in out:
        print(o["streams"], o["ratio"], o["arm"], f"{o['dH_mean']:+.3f} ± {o['dH_std']:.3f} n={o['n_seeds']} prec {o['router_precision_mean']:.2f}")


def fig(o):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"pdf.fonttype": 42, "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#666666", "axes.linewidth": 0.6, "xtick.color": "#666666",
                         "ytick.color": "#666666", "axes.grid": True, "axes.grid.axis": "y", "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.axisbelow": True})
    fig, ax = plt.subplots(figsize=(3.5, 2.2))
    for (a, lab), col, mk in zip(ARMS.items(), ("#257de0", "#f47230"), ("o", "s")):
        q = sorted([x for x in o if x["arm"] == lab], key=lambda x: x["ratio"]); xs = [x["ratio"] for x in q]
        m = np.array([x["dH_mean"] for x in q]); s = np.array([x["dH_std"] or 0 for x in q])
        ax.fill_between(xs, m - s, m + s, color=col, alpha=0.18, lw=0)
        ax.plot(xs, m, marker=mk, ms=4, lw=1.4, color=col, mec="white", mew=0.5, label=lab)
        for x in q:
            if x["n_seeds"] < 3:
                ax.annotate(f"n = {x['n_seeds']}", (x["ratio"], x["dH_mean"]), xytext=(0, 5), textcoords="offset points", ha="center", fontsize=7, color="#191919")
    ax.axhline(0, color="#666666", lw=0.7)
    ax.set_xticks(R); ax.set_xticklabels(["0.10", "0.25", "0.50", "0.75", "0.90"]); ax.set_xlabel("unknown fraction")
    ax.set_ylabel("ΔH vs F (pp)"); ax.legend(frameon=False, loc="best", handlelength=1.6)
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT / "ratio_3seed.pdf"); fig.savefig(OUT / "ratio_3seed.png", dpi=300); plt.close(fig)


if __name__ == "__main__":
    main()
