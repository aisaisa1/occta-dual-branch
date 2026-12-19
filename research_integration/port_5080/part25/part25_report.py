"""PART 25 analysis (PREREG_PART25.md §6-§8): tables, bootstrap, Holm, gates, figures. CPU, reads $VRDD_5080_ROOT/PART25/ckpt.
  python -B -m research_integration.port_5080.part25.part25_report
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from research_integration.port_5080.pace_final.part20_k2x import boot, holm
from research_integration.port_5080.part25 import part25_role_ref as P

HERE = P.HERE
PRIMARY = {"imagenet_c": P.TEST_STREAMS["imagenet_c"], "laion_c": P.TEST_STREAMS["laion_c"]}
METRICS = ("acc", "auroc", "h", "auroc_A", "fpr95", "fpr95_A", "n_sel", "unk_share_ref", "fallback_k2", "fallback_fc")


def units(rows, keep):
    """(bench, stream, seed, arm, ratio) -> mean over domains."""
    g = defaultdict(list)
    for r in rows:
        if keep(r):
            g[(r["benchmark"], r["stream"], r["seed"], r["arm"], r["ratio"])].append(r)
    return {k: {m: float(np.mean([x[m] for x in v])) for m in METRICS} | {"n_dom": len(v)} for k, v in g.items()}


def delta(U, a, b, m, benches, streams=None, ratio=0.5):
    cl = defaultdict(list)
    for (bn, st, sd, arm, r), v in U.items():
        if arm != a or bn not in benches or r != ratio or st not in benches[bn] or (streams and st not in streams):
            continue
        w = U.get((bn, st, sd, b, r))
        if w is not None:
            cl[f"{bn}|{st}"].append(v[m] - w[m])
    return cl


def bt(cl):
    return boot(cl) if cl else None


def main():
    sel = P.selected()
    rows = P.read("test")
    U = units(rows, lambda r: True)
    arms = ["A0", "A1", "A2", "A3", "A4", "A5", "A6"]
    allb = {"imagenet_c": P.TEST_STREAMS["imagenet_c"], "laion_c": P.TEST_STREAMS["laion_c"], "laion_c_i1": P.TEST_STREAMS["laion_c_i1"]}
    # ---------------- test_main.csv: per benchmark x group x arm
    main_rows = []
    for bn, sts in allb.items():
        for grp, gs in (("all", sts), ("near", [s for s in sts if s in P.NEAR]), ("far", [s for s in sts if s not in P.NEAR])):
            for a in arms:
                us = [v for (b, st, sd, arm, r), v in U.items() if b == bn and st in gs and arm == a]
                if not us:
                    continue
                seed_means = [np.mean([v["h"] for (b, st, sd, arm, r), v in U.items() if b == bn and st in gs and arm == a and sd == s])
                              for s in (1, 2, 3)]
                main_rows.append({"benchmark": bn, "group": grp, "arm": a, "tag": "diagnostic" if a in ("A5", "A6") else "blind",
                                  **{m: float(np.mean([u[m] for u in us])) for m in METRICS}, "h_sd_seeds": float(np.std(seed_means, ddof=1)),
                                  "n_units": len(us)})
    P.wcsv(HERE / "test_main.csv", main_rows)
    # ---------------- bootstrap table
    bs = []
    comps = [("A1", "A0"), ("A2", "A0"), ("A2", "A3"), ("A1", "A4"), ("A3", "A0"), ("A4", "A0"), ("A5", "A0"), ("A6", "A0"), ("A2", "A1")]
    for scope, benches in (("primary", PRIMARY), ("imagenet_c", {"imagenet_c": allb["imagenet_c"]}),
                           ("laion_c", {"laion_c": allb["laion_c"]}), ("laion_c_i1", {"laion_c_i1": allb["laion_c_i1"]})):
        for grp in ("all", "near", "far"):
            for a, b in comps:
                for m in ("h", "auroc", "auroc_A", "fpr95", "acc"):
                    strs = None if grp == "all" else (P.NEAR if grp == "near" else [s for s in P.ST if s not in P.NEAR])
                    r = bt(delta(U, a, b, m, benches, strs))
                    if r:
                        bs.append({"scope": scope, "group": grp, "comparison": f"{a}-{b}", "metric": m, **r})
    P.wcsv(HERE / "test_bootstrap.csv", bs)
    get = lambda sc, cmp, m, g="all": next(x for x in bs if x["scope"] == sc and x["comparison"] == cmp and x["metric"] == m and x["group"] == g)  # noqa: E731
    Pt = {"P1": get("primary", "A1-A0", "h"), "P2": get("primary", "A2-A0", "h"), "P3": get("primary", "A2-A3", "h")}
    H = holm({k: v["p"] for k, v in Pt.items()})
    for k, v in Pt.items():
        v["p_holm"], v["holm_reject"] = H[k]
        v["PASS"] = bool(v["mean"] > 0 and v["ci_lo"] > 0 and H[k][1])
    g2 = get("primary", "A1-A4", "h")
    G2 = {**g2, "PASS": bool(g2["mean"] > 0 and g2["ci_lo"] > 0)}
    # G3
    worst = []
    for arm in ("A2", "A1"):
        for bn in allb:
            d = delta(U, arm, "A0", "h", {bn: allb[bn]})
            worst.append({"arm": arm, "level": "benchmark", "where": bn, "dH": float(np.mean([x for v in d.values() for x in v]))})
            for k, v in d.items():
                worst.append({"arm": arm, "level": "stream", "where": k, "dH": float(np.mean(v))})
    G3 = {"min_A2": min(w["dH"] for w in worst if w["arm"] == "A2"), "min_A1": min(w["dH"] for w in worst if w["arm"] == "A1"),
          "violations_A2": [w for w in worst if w["arm"] == "A2" and w["dH"] < -0.30],
          "violations_A1": [w for w in worst if w["arm"] == "A1" and w["dH"] < -0.30]}
    G3["PASS"] = not G3["violations_A2"]
    # G4
    acc0 = {(r["benchmark"], r["stream"], r["seed"], r["domain"]): r["acc"] for r in rows if r["arm"] == "A0"}
    G4 = {"max_abs_dacc": max(abs(r["acc"] - acc0[(r["benchmark"], r["stream"], r["seed"], r["domain"])]) for r in rows)}
    G4["PASS"] = G4["max_abs_dacc"] <= 1e-6
    GL = json.loads((HERE / "G_label.json").read_text())
    dev = sel["G1_dev"]
    decision = ("GO" if (Pt["P2"]["PASS"] and Pt["P3"]["PASS"] and G2["PASS"] and G3["PASS"] and G4["PASS"])
                else "PARTIAL" if (Pt["P1"]["PASS"] or Pt["P2"]["PASS"])
                else "NO-GO")
    if decision == "GO" and not GL["identical_scores_under_label_permutation"]:
        decision = "NO-GO (G-label FAIL)"
    headroom = {"auroc": get("primary", "A5-A0", "auroc"), "h": get("primary", "A5-A0", "h")}
    # ---------------- ratio sweep
    rr = P.read("ratio")
    RU = units(rr, lambda r: True)
    rs = []
    for ratio in P.RATIOS:
        for a in ("A1", "A2", "A3", "A5"):
            for m in ("h", "auroc"):
                r = bt(delta(RU, a, "A0", m, PRIMARY, ratio=ratio))
                if r:
                    rs.append({"ratio": ratio, "comparison": f"{a}-A0", "metric": m, **r,
                               "A0_mean": float(np.mean([v[m] for k, v in RU.items() if k[3] == "A0" and k[4] == ratio]))})
    s1c = defaultdict(list)
    for (bn, st, sd, arm, r), v in RU.items():
        if arm == "A2" and r == 0.10:
            if (bn, st, sd, "A2", 0.50) not in RU:
                continue
            d10 = v["h"] - RU[(bn, st, sd, "A0", 0.10)]["h"]
            d50 = RU[(bn, st, sd, "A2", 0.50)]["h"] - RU[(bn, st, sd, "A0", 0.50)]["h"]
            s1c[f"{bn}|{st}"].append(d10 - d50)
    S1 = bt(s1c)
    P.wcsv(HERE / "ratio_sweep.csv", rs)
    # ---------------- cost
    cost = []
    for a in arms:
        x = [r for r in rows if r["arm"] == a]
        t0 = np.mean([r["sec_per_domain"] for r in rows if r["arm"] == "A0"])
        t = np.mean([r["sec_per_domain"] for r in x])
        cost.append({"arm": a, "sec_per_domain_branchA": t, "extra_vs_A0_s": t - t0, "rel_A0": t / t0,
                     "bank_mb": float(np.max([r["bank_mb"] for r in x])), "note": "CPU 1 thread BLAS, branch-A calibration + RZ only"})
    P.wcsv(HERE / "cost.csv", cost)
    res = {"selected": sel, "P": Pt, "G1": dev, "G2": G2, "G3": G3, "G4": G4, "G_label": GL, "S1": S1, "decision": decision,
           "headroom_A5_A0": headroom, "R0": json.loads((HERE / "R0_summary.json").read_text())}
    (HERE / "RESULTS.json").write_text(json.dumps(res, indent=1, default=float))
    figures(bs, rs)
    print(json.dumps({"decision": decision, **{k: {kk: v[kk] for kk in ("mean", "ci_lo", "ci_hi", "p_holm", "PASS")} for k, v in Pt.items()},
                      "G1": dev["PASS"], "G2": G2["PASS"], "G3": G3["PASS"], "G4": G4["PASS"], "G_label": GL["identical_scores_under_label_permutation"],
                      "S1": S1}, indent=1, default=float))


def figures(bs, rs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    arms = ["A1", "A2", "A3", "A4", "A5", "A6"]
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.6), constrained_layout=True)
    for ax, m, lab in ((axs[0], "auroc", "ΔAUROC vs A0"), (axs[1], "h", "ΔH vs A0")):
        for j, (g, c) in enumerate((("near", "#D55E00"), ("far", "#0072B2"))):
            xs = np.arange(len(arms)) + (j - 0.5) * 0.3
            v = [next(x for x in bs if x["scope"] == "primary" and x["group"] == g and x["comparison"] == f"{a}-A0" and x["metric"] == m) for a in arms]
            ax.errorbar(xs, [x["mean"] for x in v], yerr=[[x["mean"] - x["ci_lo"] for x in v], [x["ci_hi"] - x["mean"] for x in v]],
                        fmt="o", ms=3, color=c, capsize=2, label=g)
        ax.axhline(0, color="k", lw=0.6); ax.set_xticks(range(len(arms))); ax.set_xticklabels([a + ("*" if a in ("A5", "A6") else "") for a in arms])
        ax.set_ylabel(lab); ax.set_title("test primer (IN-C + LAION-C int 3), CI95", fontsize=8)
    axs[0].legend(fontsize=7, frameon=False); fig.text(0.01, 0.01, "* oracle (diagnostic)", fontsize=6)
    fig.savefig(HERE / "F25_1_arms.pdf"); fig.savefig(HERE / "F25_1_arms.png", dpi=200); plt.close(fig)
    if not rs:
        return
    fig, ax = plt.subplots(figsize=(3.6, 2.6), constrained_layout=True)
    for a, c in (("A1", "#E69F00"), ("A2", "#009E73"), ("A3", "#56B4E9"), ("A5", "#999999")):
        v = sorted([x for x in rs if x["comparison"] == f"{a}-A0" and x["metric"] == "h"], key=lambda x: x["ratio"])
        ax.plot([x["ratio"] for x in v], [x["mean"] for x in v], "o-", ms=3, color=c, label=a + (" (oracle)" if a == "A5" else ""))
        ax.fill_between([x["ratio"] for x in v], [x["ci_lo"] for x in v], [x["ci_hi"] for x in v], color=c, alpha=0.15, lw=0)
    ax.axhline(0, color="k", lw=0.6, label="A0"); ax.set_xlabel("fraksi unknown r (replay-ratio)"); ax.set_ylabel("ΔH vs A0")
    ax.legend(fontsize=7, frameon=False)
    fig.savefig(HERE / "F25_2_ratio.pdf"); fig.savefig(HERE / "F25_2_ratio.png", dpi=200); plt.close(fig)


if __name__ == "__main__":
    main()
