"""IJCNN Fig. 2 (figure*, 7.16 x 1.8 in): mechanism of the calibration population, four panels (a)-(d). CPU replay only.

(a) KDE of the energy of K2(F) for known (dashed) and unknown (solid) samples, references P6 known-only, P1 full batch, P7
    unknown-only (refinement on = PO_LR logits, fusion off). Stream fixed by rule BEFORE plotting: among the IN-C far-OOD
    confirmatory streams (textures, inaturalist, sun), the one with the median dAUROC(P1 - None), seed 1, domain mean.
(b) PART 20 X1, V-aff, EMA, n = 24: dAUROC vs None against the unknown share of the reference (k = 24, 18, 12, 6, 0 known),
    IN-C (5 confirmatory streams) and LAION-C int 3 (6 streams); mean +- std over seed means; markers Routed / Full from
    T5 (20_part20/X10_T5_population.csv, = Table III). Gate: w1 - w0 = 6.64 (IN-C) / 10.29 (LAION-C) +- 0.01.
(c) PART 21 C2 (batch moments, base CO w0, n 24), far-OOD: dAUROC vs base against a for -Delta and +Delta; band = 10-90 %
    quantile over the 20 random directions (same |JWd|) of their far-OOD mean. Gate: D(a 1) = +6.73 / +11.33 (+- 0.01).
(d) FIGURE/ratio_3seed.csv (5 confirmatory streams): dH vs None of K2 full batch and routed-known, mean +- std over seeds;
    router precision per ratio printed above the panel.
Sources of every panel are written to FIGURE/fig2_data/. PART 21 inputs are read-only from its worktree / checkpoints.
  python -B -m research_integration.port_5080.pace_final.part20_fig2_mechanism
"""
from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy.stats import gaussian_kde

from research_integration.port_5080.pace_final import part20_k2x as X

OUT = X.MIR / "FIGURE"; DATA = OUT / "fig2_data"
P21 = Path(os.environ.get("P21_TREE", "/home/aisya/work/port5080_part21")) / "research_integration/port_5080/PACE_FINAL/21_theory"
P21CK = Path(os.environ["VRDD_5080_ROOT"]) / "PART21" / "ckpt"
FAR_IN = [s for s in X.CONF["imagenet_c"] if s in X.FAR]
# Okabe-Ito
COL = {"full": "#0072B2", "routed": "#E69F00", "known": "#CC79A7", "unknown": "#009E73", "random": "#999999", "ink": "#000000"}
MK = {"full": "o", "routed": "s", "known": "^", "unknown": "D"}


def rd(p):
    with open(p) as f:
        return list(csv.DictReader(f))


def wcsv(name, rows):
    X.wcsv(DATA / name, [{k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()} for r in rows])


# ---------------------------------------------------------------- (a)
def panel_a():
    sel = []
    for st in FAR_IN:
        d = []
        for k in X.keys("imagenet_c"):
            z = X.load("imagenet_c", st, 1, k, ("L1",)); f = X.feat(z["L1"]); y = z["y"]; kn = y >= 0
            K = X.to_logit(X.K2X()(f)); d.append(100 * (X.roc_auc_score(kn, X.lse(K)) - X.roc_auc_score(kn, X.lse(z["L1"].astype(np.float64)))))
        sel.append({"stream": st, "seed": 1, "dAUROC_P1_minus_None_domain_mean": float(np.mean(d))})
    order = sorted(sel, key=lambda r: r["dAUROC_P1_minus_None_domain_mean"]); chosen = order[len(order) // 2]["stream"]
    for r in sel:
        r["chosen"] = r["stream"] == chosen
        r["rule"] = "IN-C far-OOD confirmatory streams (textures, inaturalist, sun); seed 1; dAUROC(P1 - None) = domain mean of AUROC(energy K2(F)) - AUROC(energy F); stream with the median value"
    wcsv("a_stream_selection.csv", sel)
    E = {p: {"known": [], "unknown": []} for p in ("P6", "P1", "P7")}; K = {p: X.K2X() for p in E}
    for k in X.keys("imagenet_c"):
        z = X.load("imagenet_c", chosen, 1, k, ("L1",)); f = X.feat(z["L1"]); y = z["y"]; kn = y >= 0; nb = len(y) // 64
        knb = list(kn.reshape(nb, 64))
        for p, m in (("P6", knb), ("P1", None), ("P7", [~q for q in knb])):
            e = X.lse(X.to_logit(K[p](f, m, m))); E[p]["known"].append(e[kn]); E[p]["unknown"].append(e[~kn])
    E = {p: {g: np.concatenate(v) for g, v in d.items()} for p, d in E.items()}
    lo = min(v.min() for d in E.values() for v in d.values()) - 0.3; hi = max(np.percentile(v, 99.8) for d in E.values() for v in d.values())
    grid = np.linspace(lo, hi, 400); rows, curves = [], {}
    rng = np.random.default_rng(0)
    for p, d in E.items():
        for g, v in d.items():
            s = v if len(v) <= 20000 else rng.choice(v, 20000, replace=False)  # KDE on a fixed random subsample (seed 0)
            dens = gaussian_kde(s)(grid); curves[(p, g)] = dens
            rows += [{"reference": p, "group": g, "energy": float(x), "density": float(y_)} for x, y_ in zip(grid, dens)]
    summ = [{"reference": p, "group": g, "n": len(v), "mean": float(v.mean()), "std": float(v.std())} for p, d in E.items() for g, v in d.items()]
    for p in E:
        summ.append({"reference": p, "group": "AUROC known vs unknown (%)", "n": len(E[p]["known"]) + len(E[p]["unknown"]),
                     "mean": 100 * float(X.roc_auc_score(np.r_[np.ones(len(E[p]["known"])), np.zeros(len(E[p]["unknown"]))], np.r_[E[p]["known"], E[p]["unknown"]]))})
    wcsv("a_kde.csv", rows); wcsv("a_energy_summary.csv", summ)
    return chosen, grid, curves, sel


# ---------------------------------------------------------------- (b)
def panel_b():
    R = [r for r in rd(X.MIR / "20_part20/X1_lambda_sweep_per_domain.csv") if r["variant"] == "V-aff" and r["n"] == "24"]
    out, gate = [], {}
    for bn in ("imagenet_c", "laion_c"):
        sts = X.CONF[bn]; ks = sorted({int(r["k"]) for r in R if r["benchmark"] == bn}, reverse=True)
        per = {}
        for k in ks:
            for sd in (1, 2, 3):
                q = [float(r["dauroc"]) for r in R if r["benchmark"] == bn and int(r["k"]) == k and int(r["seed"]) == sd and r["stream"] in sts]
                U = {}
                for r in R:
                    if r["benchmark"] == bn and int(r["k"]) == k and int(r["seed"]) == sd and r["stream"] in sts:
                        U.setdefault(r["stream"], []).append(float(r["dauroc"]))
                per[(k, sd)] = float(np.mean([np.mean(v) for v in U.values()])); assert len(q) == 15 * len(sts) if bn == "imagenet_c" else len(q) == 6 * len(sts)
        for k in ks:
            v = [per[(k, sd)] for sd in (1, 2, 3)]
            out.append({"benchmark": bn, "streams": len(sts), "k_known_of_24": k, "unknown_share_pct": 100 * (24 - k) / 24, "dAUROC_mean": float(np.mean(v)),
                        "dAUROC_std_seeds": float(np.std(v, ddof=1)), **{f"dAUROC_seed{sd}": per[(k, sd)] for sd in (1, 2, 3)}})
        w1w0 = np.mean([per[(0, sd)] for sd in (1, 2, 3)]) - np.mean([per[(24, sd)] for sd in (1, 2, 3)])
        exp = {"imagenet_c": 6.64, "laion_c": 10.29}[bn]; gate[bn] = {"w1_minus_w0": float(w1w0), "expected": exp, "pass": abs(w1w0 - exp) <= 0.01}
    T = {(r["benchmark"], r["arm"]): r for r in rd(X.MIR / "20_part20/X10_T5_population.csv") if r["group"] == "all"}
    pop = {(r["benchmark"], r["arm"]): r for r in rd(X.MIR / "04_population/population_ablation.csv") if r["ood"] == "avg_confirmatory"}
    mk = [{"benchmark": bn, "marker": nm, "arm": a, "unknown_share_pct": 100 * float(pop[(bn, a)]["contamination"]) if a == "P2" else 50.0,
           "dAUROC_vs_None": float(T[(bn, a)]["dauroc_vs_P0"]), "source": "20_part20/X10_T5_population.csv (Table III); x of Routed = contamination, 04_population/population_ablation.csv"}
          for bn in ("imagenet_c", "laion_c") for nm, a in (("Routed", "P2"), ("Full", "P1"))]
    wcsv("b_x1_composition.csv", out); wcsv("b_markers_table3.csv", mk)
    return out, mk, gate


# ---------------------------------------------------------------- (c)
def panel_c():
    S = rd(P21 / "C2_summary.csv"); out, gate = [], {}
    for bn in ("imagenet_c", "laion_c"):
        for dr in ("-Delta", "+Delta"):
            out.append({"benchmark": bn, "direction": dr, "a": 0.0, "dAUROC_mean": 0.0, "ci_lo": 0.0, "ci_hi": 0.0})
            for a in (0.25, 0.5, 1.0):
                r = next(x for x in S if (x["benchmark"], x["group"], x["moments"], x["direction"], float(x["a"]), x["metric"]) == (bn, "far", "batch", dr, a, "dauroc"))
                out.append({"benchmark": bn, "direction": dr, "a": a, "dAUROC_mean": float(r["mean"]), "ci_lo": float(r["ci_lo"]), "ci_hi": float(r["ci_hi"])})
        # random band: per direction j, far-OOD mean (mean of stream x seed unit means) of dAUROC_j, then 10 / 90 % over j
        units = [u for u in ((bn, st, sd) for st in X.CONF[bn] if st in X.FAR for sd in (1, 2, 3))]
        for ia, a in enumerate((0.25, 0.5, 1.0)):
            um = []
            for u in units:
                with np.load(P21CK / "c2" / ("__".join(map(str, u)) + ".npz"), allow_pickle=False) as z:
                    raw = z["random_delta"]
                nd = raw.shape[0] // 52; assert raw.shape == (52 * nd, 20)
                um.append(raw.reshape(nd, 52, 20)[:, ia * 8 + 1].mean(0))  # batch moments, a index ia, kind random, metric auroc
            m = np.mean(um, 0); out.append({"benchmark": bn, "direction": "random q10-q90 of 20", "a": a, "dAUROC_mean": float(np.median(m)),
                                            "ci_lo": float(np.percentile(m, 10)), "ci_hi": float(np.percentile(m, 90))})
        out.append({"benchmark": bn, "direction": "random q10-q90 of 20", "a": 0.0, "dAUROC_mean": 0.0, "ci_lo": 0.0, "ci_hi": 0.0})
        r1 = json.loads((P21 / "C2_rules.json").read_text())[bn]["R1"]["mean"]
        exp = {"imagenet_c": 6.73, "laion_c": 11.33}[bn]
        # recompute D from the checkpoint rows (unrounded): per domain -Delta(a 1) - median_20 random(a 1)
        D = {}
        for u in units:
            with np.load(P21CK / "c2" / ("__".join(map(str, u)) + ".npz"), allow_pickle=False) as z:
                rows = json.loads(str(z["rows"]))
            a = {r["domain_index"]: r["dauroc"] for r in rows if r["moments"] == "batch" and r["direction"] == "-Delta" and r["a"] == 1.0}
            b = {r["domain_index"]: r["dauroc"] for r in rows if r["moments"] == "batch" and r["direction"] == "random" and r["a"] == 1.0}
            D[u] = np.mean([a[i] - b[i] for i in a])
        dm = float(np.mean(list(D.values())))
        gate[bn] = {"D_recomputed": dm, "D_C2_rules": r1, "expected_SUMMARY": exp, "pass": abs(dm - exp) <= 0.01 and abs(r1 - exp) <= 0.01}
    wcsv("c_direction.csv", out)
    return out, gate


# ---------------------------------------------------------------- (d)
def panel_d():
    R = [r for r in rd(OUT / "ratio_3seed.csv") if r["streams"] == "5 confirmatory"]
    out = [{k: r[k] for k in ("ratio", "arm", "dH_mean", "dH_std", "n_seeds", "complete", "router_precision_mean", "router_precision_std")} for r in R]
    wcsv("d_ratio.csv", out)
    return out


# ---------------------------------------------------------------- figure
def figure(a, b, c, d):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager as fm
    from matplotlib.lines import Line2D
    for f in ("/usr/share/fonts/truetype/croscore/Tinos-Regular.ttf", "/usr/share/fonts/truetype/croscore/Tinos-Italic.ttf",
              "/usr/share/fonts/truetype/croscore/Tinos-Bold.ttf"):  # Tinos = TrueType, metric-compatible with Times New Roman
        if Path(f).is_file():
            fm.fontManager.addfont(f)
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Tinos", "STIXGeneral"], "mathtext.fontset": "stix",
                         "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8, "pdf.fonttype": 42, "ps.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                         "xtick.major.size": 2.5, "ytick.major.size": 2.5, "axes.grid": False, "lines.linewidth": 1.2})
    fig, ax = plt.subplots(1, 4, figsize=(7.16, 1.8))
    # (a)
    chosen, grid, curves, _ = a
    for p, c_ in (("P6", "known"), ("P1", "full"), ("P7", "unknown")):
        ax[0].plot(grid, curves[(p, "known")], color=COL[c_], ls="--", lw=1.0)
        ax[0].plot(grid, curves[(p, "unknown")], color=COL[c_], ls="-", lw=1.0)
    ax[0].set_xlabel("energy"); ax[0].set_ylabel("density"); ax[0].set_yticks([])
    # (b)
    out, mk, _ = b
    for bn, ls in (("imagenet_c", "-"), ("laion_c", "--")):
        q = sorted([r for r in out if r["benchmark"] == bn], key=lambda r: r["unknown_share_pct"]); x = np.array([r["unknown_share_pct"] for r in q])
        m = np.array([r["dAUROC_mean"] for r in q]); s = np.array([r["dAUROC_std_seeds"] for r in q])
        ax[1].fill_between(x, m - s, m + s, color=COL["ink"], alpha=0.12, lw=0); ax[1].plot(x, m, color=COL["ink"], ls=ls, lw=1.0)
        ax[1].plot(x[0], m[0], MK["known"], color=COL["known"], ms=4.5, mec="white", mew=0.4); ax[1].plot(x[-1], m[-1], MK["unknown"], color=COL["unknown"], ms=4, mec="white", mew=0.4)
        for r in [r for r in mk if r["benchmark"] == bn]:
            k = "routed" if r["marker"] == "Routed" else "full"
            ax[1].plot(r["unknown_share_pct"], r["dAUROC_vs_None"], MK[k], color=COL[k], ms=4.5 if k == "full" else 4, mec="white", mew=0.4)
    ax[1].axhline(0, color="#666666", lw=0.5); ax[1].set_xlabel("unknown share of reference (%)"); ax[1].set_ylabel(r"$\Delta$AUROC vs None (pp)"); ax[1].set_xticks([0, 25, 50, 75, 100])
    # (c)
    out, _ = c
    for bn, ls in (("imagenet_c", "-"), ("laion_c", "--")):
        rq = sorted([r for r in out if r["benchmark"] == bn and r["direction"].startswith("random")], key=lambda r: r["a"])
        ax[2].fill_between([r["a"] for r in rq], [r["ci_lo"] for r in rq], [r["ci_hi"] for r in rq], color=COL["random"], alpha=0.25, lw=0)
        ax[2].plot([r["a"] for r in rq], [r["dAUROC_mean"] for r in rq], color=COL["random"], ls=ls, lw=0.8)
        for dr, k in (("-Delta", "unknown"), ("+Delta", "known")):
            q = sorted([r for r in out if r["benchmark"] == bn and r["direction"] == dr], key=lambda r: r["a"])
            ax[2].plot([r["a"] for r in q], [r["dAUROC_mean"] for r in q], color=COL[k], ls=ls, marker=MK[k], ms=3.2, mec="white", mew=0.3)
    ax[2].axhline(0, color="#666666", lw=0.5); ax[2].set_xticks([0, 0.25, 0.5, 1]); ax[2].set_xticklabels(["0", "0.25", "0.5", "1"])
    ax[2].set_xlabel(r"shift length $a$ (units of $\Vert\Delta\Vert$)"); ax[2].set_ylabel(r"$\Delta$AUROC vs base (pp)")
    # (d)
    for arm, k in (("K2 full batch", "full"), ("K2 routed-known", "routed")):
        q = sorted([r for r in d if r["arm"] == arm], key=lambda r: float(r["ratio"])); x = [100 * float(r["ratio"]) for r in q]
        m = np.array([float(r["dH_mean"]) for r in q]); s = np.array([float(r["dH_std"]) for r in q])
        ax[3].fill_between(x, m - s, m + s, color=COL[k], alpha=0.18, lw=0); ax[3].plot(x, m, color=COL[k], marker=MK[k], ms=3.5, mec="white", mew=0.3)
    ax[3].axhline(0, color="#666666", lw=0.5); ax[3].set_xticks([10, 25, 50, 75, 90]); ax[3].set_xlabel("unknown fraction (%)"); ax[3].set_ylabel(r"$\Delta$H vs None (pp)")
    ax[3].set_ylim(0, None); top = ax[3].get_ylim()[1]
    pr = {float(r["ratio"]): float(r["router_precision_mean"]) for r in d if r["arm"] == "K2 full batch"}
    for r_, p_ in pr.items():
        ax[3].text(100 * r_, 1.02, f"{p_:.0f}", transform=ax[3].get_xaxis_transform(), ha="center", va="bottom", fontsize=6.5, color="#333333")
    ax[3].text(-0.10, 1.02, "prec. (%)", transform=ax[3].transAxes, ha="right", va="bottom", fontsize=6.5, color="#333333")
    for i, x_ in enumerate(ax):
        x_.text(0.5, -0.42, f"({'abcd'[i]})", transform=x_.transAxes, ha="center", va="top", fontsize=8)
    H = [Line2D([], [], color=COL["full"], marker="o", ms=4, label="full batch (P1)"), Line2D([], [], color=COL["routed"], marker="s", ms=3.6, label="routed (P2)"),
         Line2D([], [], color=COL["known"], marker="^", ms=4, label=r"known-only (P6) / $+\Delta$"), Line2D([], [], color=COL["unknown"], marker="D", ms=3.4, label=r"unknown-only (P7) / $-\Delta$"),
         Line2D([], [], color=COL["random"], lw=4, alpha=0.5, label="random"), Line2D([], [], color=COL["ink"], ls="-", label="IN-C / unknown (a)"),
         Line2D([], [], color=COL["ink"], ls="--", label="LAION-C / known (a)")]
    fig.legend(handles=H, loc="upper center", ncol=7, frameon=False, bbox_to_anchor=(0.5, 1.0), handlelength=1.8, columnspacing=1.0, handletextpad=0.4, fontsize=7)
    fig.subplots_adjust(left=0.055, right=0.995, top=0.78, bottom=0.30, wspace=0.42)
    fig.savefig(OUT / "fig2_mechanism.pdf"); fig.savefig(OUT / "fig2_mechanism.png", dpi=300); plt.close(fig)


def main():
    DATA.mkdir(parents=True, exist_ok=True)
    b = panel_b(); c = panel_c(); gate = {"b_X1_w1_minus_w0": b[2], "c_C2_D": c[1]}
    gate["r050_ratio_gate"] = json.loads((OUT / "ratio_3seed_gate.json").read_text())
    ok = all(v["pass"] for g in (b[2], c[1]) for v in g.values()) and gate["r050_ratio_gate"]["pass"]
    gate["pass"] = ok; (DATA / "GATES.json").write_text(json.dumps(gate, indent=1, default=lambda o: o.item()) + "\n"); print(json.dumps(gate, indent=1, default=lambda o: o.item()))
    if not ok:
        sys.exit("HARD FAIL: fig2 gate")
    a = panel_a(); print("panel (a) stream:", a[0], a[3])
    figure(a, b, c, panel_d())


if __name__ == "__main__":
    main()
