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
    # ridgeline: KDE per group, Scott bandwidth, cut = 0 (evaluated only inside the data range of that group),
    # x axis cut at the pooled 0.5-99.5 % quantiles; KDE on a fixed random subsample of 20000 (seed 0) when larger
    pool = np.concatenate([v for d in E.values() for v in d.values()]); xlo, xhi = np.percentile(pool, [0.5, 99.5])
    rows, curves, rng = [], {}, np.random.default_rng(0)
    for p, d in E.items():
        for g, v in d.items():
            s = v if len(v) <= 20000 else rng.choice(v, 20000, replace=False)
            grid = np.linspace(max(v.min(), xlo), min(v.max(), xhi), 400); dens = gaussian_kde(s, bw_method="scott")(grid); curves[(p, g)] = (grid, dens)
            rows += [{"reference": p, "group": g, "energy": float(x), "density": float(y_)} for x, y_ in zip(grid, dens)]
    summ = [{"reference": p, "group": g, "n": len(v), "mean": float(v.mean()), "std": float(v.std())} for p, d in E.items() for g, v in d.items()]
    au = {}
    for p in E:
        au[p] = 100 * float(X.roc_auc_score(np.r_[np.ones(len(E[p]["known"])), np.zeros(len(E[p]["unknown"]))], np.r_[E[p]["known"], E[p]["unknown"]]))
        summ.append({"reference": p, "group": "AUROC known vs unknown (%), pooled 15 domains", "n": len(E[p]["known"]) + len(E[p]["unknown"]), "mean": au[p]})
    summ.append({"reference": "x axis", "group": "pooled 0.5 / 99.5 % quantiles", "n": len(pool), "mean": float(xlo), "std": float(xhi)})
    wcsv("a_kde.csv", rows); wcsv("a_energy_summary.csv", summ)
    return chosen, (xlo, xhi), curves, sel, au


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


# ---------------------------------------------------------------- figure (design v2, 15 Dec 2026)
LW_MAIN, LW_CTX, LW_FULL = 1.6, 0.8, 2.0
CC = {"full": "#0072B2", "routed": "#E69F00", "known": "#C0504D", "unknown": "#009E73", "ctx": "#9E9E9E", "ink": "#222222"}
BN_STYLE = {"imagenet_c": {"lw": LW_MAIN, "alpha": 1.0}, "laion_c": {"lw": LW_CTX, "alpha": 0.5}}


def _style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager as fm
    for f in ("/usr/share/fonts/truetype/croscore/Tinos-Regular.ttf", "/usr/share/fonts/truetype/croscore/Tinos-Italic.ttf",
              "/usr/share/fonts/truetype/croscore/Tinos-Bold.ttf"):  # Tinos = TrueType, metric-compatible with Times New Roman
        if Path(f).is_file():
            fm.fontManager.addfont(f)
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Tinos", "STIXGeneral"], "mathtext.fontset": "stix",
                         "font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.titlesize": 8, "axes.titleweight": "bold",
                         "pdf.fonttype": 42, "ps.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False,
                         "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
                         "axes.labelpad": 2, "axes.titlepad": 4})
    return plt


def _a(ax, a):
    chosen, (xlo, xhi), curves, _, au = a
    rows = (("P6", "known", "Known-only ref"), ("P1", "full", "Full batch (PACE)"), ("P7", "unknown", "Unknown-only ref"))
    for i, (p, k, nm) in enumerate(rows):
        base = (len(rows) - 1 - i) * 1.0; top = max(curves[(p, g)][1].max() for g in ("known", "unknown")); sc = 0.92 / top
        gk, dk = curves[(p, "known")]; gu, du = curves[(p, "unknown")]
        ax.fill_between(gk, base, base + dk * sc, color=CC[k], alpha=0.35, lw=0)
        ax.plot(gu, base + du * sc, color=CC[k], lw=LW_FULL if k == "full" else LW_MAIN)
        ax.axhline(base, color=CC["ctx"], lw=0.5)
        ax.text(0.99, base + 0.62, f"AUROC {au[p]:.1f}", transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=7, color=CC["ink"])
    ax.set_yticks([(len(rows) - 1 - i) + 0.35 for i in range(len(rows))], [r[2] for r in rows]); ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False); ax.set_xlim(xlo, xhi); ax.set_ylim(-0.05, len(rows) - 0.05)
    ax.set_title("Score distributions"); return f"energy score (higher = known)\nfilled = known, line = unknown"


def _b(ax, b):
    from matplotlib.collections import LineCollection
    from matplotlib.colors import LinearSegmentedColormap
    out, mk, _ = b; cm = LinearSegmentedColormap.from_list("ku", [CC["known"], CC["unknown"]])
    ends = {}
    for bn in ("laion_c", "imagenet_c"):
        q = sorted([r for r in out if r["benchmark"] == bn], key=lambda r: r["unknown_share_pct"]); x = np.array([r["unknown_share_pct"] for r in q])
        m = np.array([r["dAUROC_mean"] for r in q]); s = np.array([r["dAUROC_std_seeds"] for r in q]); st = BN_STYLE[bn]
        ax.fill_between(x, m - s, m + s, color=CC["ctx"], alpha=0.2 * st["alpha"], lw=0)
        xf = np.linspace(0, 100, 201); yf = np.interp(xf, x, m); seg = np.stack([np.c_[xf[:-1], yf[:-1]], np.c_[xf[1:], yf[1:]]], 1)
        lc = LineCollection(seg, cmap=cm, norm=matplotlib_norm(), lw=st["lw"], alpha=st["alpha"], capstyle="round"); lc.set_array((xf[:-1] + xf[1:]) / 2); ax.add_collection(lc)
        ends[bn] = m[-1]
        for r in [r for r in mk if r["benchmark"] == bn]:
            k = "routed" if r["marker"] == "Routed" else "full"
            ax.plot(r["unknown_share_pct"], r["dAUROC_vs_None"], MK[k], color=CC[k], ms=4.5 if bn == "imagenet_c" else 3.5, alpha=st["alpha"], mec="white", mew=0.4, zorder=5)
    r_in = {r["marker"]: r for r in mk if r["benchmark"] == "imagenet_c"}
    ax.annotate("Routed", (r_in["Routed"]["unknown_share_pct"], r_in["Routed"]["dAUROC_vs_None"]), xytext=(-5, 0), textcoords="offset points", ha="right", va="center", fontsize=7, color=CC["routed"])
    ax.annotate("Full batch", (r_in["Full"]["unknown_share_pct"], r_in["Full"]["dAUROC_vs_None"]), xytext=(-4, 4), textcoords="offset points", ha="right", va="bottom", fontsize=7, color=CC["full"])
    ax.axhline(0, color=CC["ctx"], lw=LW_CTX, zorder=0); ax.text(99, -0.3, "no calibration", ha="right", va="top", fontsize=7, color=CC["ctx"])
    ax.text(101, ends["imagenet_c"] - 0.2, "IN-C", ha="left", va="top", fontsize=7, color=CC["ink"]); ax.text(101, ends["laion_c"] + 0.2, "LAION-C", ha="left", va="bottom", fontsize=7, color=CC["ink"], alpha=0.7)
    ax.text(0.04, 0.02, "known-heavy reference hurts", transform=ax.transAxes, ha="left", va="bottom", fontsize=7, color=CC["known"])
    ax.set_xlim(-3, 100); ax.set_ylim(-7.6, None); ax.set_xticks([0, 25, 50, 75, 100]); ax.set_ylabel("ΔAUROC (pp)"); ax.set_title("Reference composition")
    return "unknown share of reference (%)\n "


def matplotlib_norm():
    from matplotlib.colors import Normalize
    return Normalize(0, 100)


def _c(ax, c, D):
    out, _ = c; mid = {}
    for bn in ("laion_c", "imagenet_c"):
        st = BN_STYLE[bn]; rq = sorted([r for r in out if r["benchmark"] == bn and r["direction"].startswith("random")], key=lambda r: r["a"])
        ax.fill_between([r["a"] for r in rq], [r["ci_lo"] for r in rq], [r["ci_hi"] for r in rq], color=CC["ctx"], alpha=0.35 * st["alpha"], lw=0)
        ax.plot([r["a"] for r in rq], [r["dAUROC_mean"] for r in rq], color=CC["ctx"], lw=LW_CTX, alpha=st["alpha"])
        mid[bn] = {"random": rq[-1]["dAUROC_mean"]}
        for dr, k in (("-Delta", "unknown"), ("+Delta", "known")):
            q = sorted([r for r in out if r["benchmark"] == bn and r["direction"] == dr], key=lambda r: r["a"])
            ax.plot([r["a"] for r in q], [r["dAUROC_mean"] for r in q], color=CC[k], lw=st["lw"], alpha=st["alpha"], solid_capstyle="round")
            mid[bn][dr] = q[-1]["dAUROC_mean"]
    ax.text(0.04, 0.99, "away from\nunknown mean (−Δ)", transform=ax.transAxes, ha="left", va="top", fontsize=7, color=CC["unknown"])
    ax.text(0.04, 0.01, "toward\nunknown mean (+Δ)", transform=ax.transAxes, ha="left", va="bottom", fontsize=7, color=CC["known"])
    ax.text(0.62, mid["imagenet_c"]["random"] - 1.0, "20 random\ndirections", ha="center", va="top", fontsize=7, color="#707070")
    y0, y1 = mid["imagenet_c"]["random"], mid["imagenet_c"]["-Delta"]; xb = 1.06
    ax.plot([xb - 0.02, xb, xb, xb - 0.02], [y0, y0, y1, y1], color=CC["ink"], lw=0.7, clip_on=False)
    ax.text(xb + 0.02, (y0 + y1) / 2, f"{D['imagenet_c']:+.1f}", ha="left", va="center", fontsize=7, color=CC["ink"])
    ax.text(1.02, mid["laion_c"]["-Delta"], "LAION-C", ha="left", va="center", fontsize=7, color=CC["ink"], alpha=0.7)
    ax.axhline(0, color=CC["ctx"], lw=0.5, zorder=0)
    ax.set_xlim(-0.03, 1.0); ax.set_xticks([0, 0.25, 0.5, 1], ["0", "0.25", "0.5", "1"]); ax.set_ylabel("ΔAUROC (pp)"); ax.set_title("Causal test")
    return "shift length a (units of ‖Δ‖)\n "


def _d(ax, d):
    lab = {}
    for arm, k in (("K2 routed-known", "routed"), ("K2 full batch", "full")):
        q = sorted([r for r in d if r["arm"] == arm], key=lambda r: float(r["ratio"])); x = np.array([100 * float(r["ratio"]) for r in q])
        m = np.array([float(r["dH_mean"]) for r in q]); s = np.array([float(r["dH_std"]) for r in q])
        ax.fill_between(x, m - s, m + s, color=CC[k], alpha=0.2, lw=0); ax.plot(x, m, color=CC[k], lw=LW_FULL if k == "full" else LW_MAIN, marker=MK[k], ms=3.2, mec="white", mew=0.3)
        lab[k] = (x, m)
    ax.text(25, lab["full"][1][1] + 0.07, "Full batch", ha="center", va="bottom", fontsize=7, color=CC["full"])
    ax.text(25, lab["routed"][1][1] - 0.07, "Routed", ha="center", va="top", fontsize=7, color=CC["routed"])
    ax.annotate("routed ≈ full", xy=(90, lab["routed"][1][-1]), xytext=(66, 0.17), fontsize=7, color=CC["ink"], ha="center",
                arrowprops=dict(arrowstyle="-|>", lw=0.6, color=CC["ink"], shrinkA=1, shrinkB=3, mutation_scale=6))
    ax.axhline(0, color=CC["ctx"], lw=LW_CTX, zorder=0); ax.text(12, 0.02, "no calibration", ha="left", va="bottom", fontsize=7, color=CC["ctx"])
    pr = {float(r["ratio"]): float(r["router_precision_mean"]) for r in d if r["arm"] == "K2 full batch"}
    ax.set_xlim(5, 95); ax.set_ylim(-0.02, max(lab["full"][1]) + 0.2); ax.set_ylabel("ΔH (pp)"); ax.set_title("Unknown fraction")
    ax.set_xticks([10, 25, 50, 75, 90], [f"{100 * k:.0f}\n{pr[k]:.0f}" for k in sorted(pr)])  # 2nd row = router precision (%)
    return "unknown fraction in test batch (%)\nrow 2: router precision (%)"


# ---------------------------------------------------------------- 3-panel design v3 (15 Dec 2026): finding titles, no gradient
V3 = {"full": "#0072B2", "routed": "#E69F00", "lo": "#D55E00", "hi": "#009E73", "in": "#000000", "laion": "#8C8C8C", "ctx": "#9E9E9E", "ink": "#222222"}


def panel_c_std():
    """-Delta / +Delta far-OOD dAUROC per seed (mean over far streams of the unit domain mean) from the PART 21 C2 checkpoints;
    std over the 3 seed means (ddof 1). The seed-mean average must equal C2_summary (checked)."""
    S = rd(P21 / "C2_summary.csv"); out = []
    for bn in ("imagenet_c", "laion_c"):
        sts = [st for st in X.CONF[bn] if st in X.FAR]
        for dr in ("-Delta", "+Delta"):
            for a in (0.25, 0.5, 1.0):
                sm = []
                for sd in (1, 2, 3):
                    um = []
                    for st in sts:
                        with np.load(P21CK / "c2" / f"{bn}__{st}__{sd}.npz", allow_pickle=False) as z:
                            rows = json.loads(str(z["rows"]))
                        um.append(np.mean([r["dauroc"] for r in rows if r["moments"] == "batch" and r["direction"] == dr and r["a"] == a]))
                    sm.append(float(np.mean(um)))
                ref = float(next(x["mean"] for x in S if (x["benchmark"], x["group"], x["moments"], x["direction"], float(x["a"]), x["metric"]) == (bn, "far", "batch", dr, a, "dauroc")))
                assert abs(np.mean(sm) - ref) < 1e-6, (bn, dr, a, np.mean(sm), ref)
                out.append({"benchmark": bn, "direction": dr, "a": a, "dAUROC_mean": float(np.mean(sm)), "dAUROC_std_seeds": float(np.std(sm, ddof=1)),
                            **{f"dAUROC_seed{sd}": v for sd, v in zip((1, 2, 3), sm)}, "far_streams": len(sts)})
    wcsv("c_direction_seed_std.csv", out)
    return out


def _end(ax, x, y, which, bn):
    big = bn == "imagenet_c"
    if which == "lo":
        ax.plot(x, y, "^", color=V3["lo"], ms=4.2 if big else 3.0, mec="white", mew=0.4, zorder=6, clip_on=False)
    else:
        ax.plot(x, y, "D", color=V3["hi"], ms=3.8 if big else 2.7, mec="white", mew=0.4, zorder=6, clip_on=False)


def _b3(ax, b):
    out, mk, _ = b; ends = {}
    for bn in ("laion_c", "imagenet_c"):
        q = sorted([r for r in out if r["benchmark"] == bn], key=lambda r: r["unknown_share_pct"]); x = np.array([r["unknown_share_pct"] for r in q])
        m = np.array([r["dAUROC_mean"] for r in q]); s = np.array([r["dAUROC_std_seeds"] for r in q]); col = V3["in" if bn == "imagenet_c" else "laion"]
        ax.fill_between(x, m - s, m + s, color=col, alpha=0.2, lw=0)
        ax.plot(x, m, color=col, lw=1.6 if bn == "imagenet_c" else 1.0, solid_capstyle="round", zorder=3)
        _end(ax, x[0], m[0], "lo", bn); _end(ax, x[-1], m[-1], "hi", bn); ends[bn] = m[-1]
        for r in [r for r in mk if r["benchmark"] == bn]:
            k = "routed" if r["marker"] == "Routed" else "full"
            if bn == "imagenet_c":
                ax.plot(r["unknown_share_pct"], r["dAUROC_vs_None"], MK[k], color=V3[k], ms=4.6, mec="white", mew=0.4, zorder=7)
            else:
                ax.plot(r["unknown_share_pct"], r["dAUROC_vs_None"], MK[k], mfc="none", mec=V3[k], ms=3.0, mew=0.7, zorder=7)
    r_in = {r["marker"]: r for r in mk if r["benchmark"] == "imagenet_c"}
    pR = (r_in["Routed"]["unknown_share_pct"], r_in["Routed"]["dAUROC_vs_None"]); pF = (r_in["Full"]["unknown_share_pct"], r_in["Full"]["dAUROC_vs_None"])
    ax.annotate("", xy=pF, xytext=pR, arrowprops=dict(arrowstyle="-|>", lw=0.8, color=V3["ink"], shrinkA=3.5, shrinkB=3.5, mutation_scale=7,
                                                         connectionstyle="arc3,rad=0"), zorder=8)
    ax.text((pR[0] + pF[0]) / 2 - 1.5, (pR[1] + pF[1]) / 2 + 0.45, "PACE", ha="center", va="bottom", fontsize=7, color=V3["ink"], fontstyle="italic", rotation=0)
    ax.text(pR[0] - 3, pR[1], "Routed", ha="right", va="center", fontsize=7, color=V3["routed"])
    ax.text(pF[0] + 3.5, pF[1] - 0.6, "Full batch", ha="left", va="top", fontsize=7, color=V3["full"])
    ax.axhline(0, color=V3["ctx"], lw=0.6, zorder=0); ax.text(99, -0.35, "no calibration", ha="right", va="top", fontsize=7, color=V3["ctx"])
    ax.text(103, ends["imagenet_c"], "IN-C", ha="left", va="center", fontsize=7, color=V3["in"])
    ax.text(103, ends["laion_c"], "LAION-C", ha="left", va="center", fontsize=7, color=V3["laion"])
    ax.set_xlim(-3, 100); ax.set_xticks([0, 25, 50, 75, 100]); ax.set_yticks([-5, 0, 5]); ax.set_ylabel("ΔAUROC (pp)")
    ax.set_title("Unknowns in the reference help detection")
    return "unknown share of reference (%)"


def _c3(ax, c, cs, D):
    out, _ = c; tip = {}
    for bn in ("laion_c", "imagenet_c"):
        big = bn == "imagenet_c"; rq = sorted([r for r in out if r["benchmark"] == bn and r["direction"].startswith("random")], key=lambda r: r["a"])
        ax.fill_between([r["a"] for r in rq], [r["ci_lo"] for r in rq], [r["ci_hi"] for r in rq], color=V3["ctx"], alpha=0.3 if big else 0.15, lw=0)
        ax.plot([r["a"] for r in rq], [r["dAUROC_mean"] for r in rq], color=V3["ctx"], lw=0.8, alpha=1.0 if big else 0.6)
        tip[bn] = {"random": rq[-1]["dAUROC_mean"]}
        for dr, k in (("-Delta", "hi"), ("+Delta", "lo")):
            q = [{"a": 0.0, "dAUROC_mean": 0.0, "dAUROC_std_seeds": 0.0}] + sorted([r for r in cs if r["benchmark"] == bn and r["direction"] == dr], key=lambda r: r["a"])
            x = np.array([r["a"] for r in q]); m = np.array([r["dAUROC_mean"] for r in q]); s = np.array([r["dAUROC_std_seeds"] for r in q])
            if big:
                ax.fill_between(x, m - s, m + s, color=V3[k], alpha=0.2, lw=0)
            ax.plot(x, m, color=V3[k], lw=1.6 if big else 1.0, alpha=1.0 if big else 0.55, solid_capstyle="round")
            _end(ax, x[-1], m[-1], k, bn); tip[bn][dr] = m[-1]
    ax.text(0.03, 0.98, "away from unknown\nmean (−Δ)", transform=ax.transAxes, ha="left", va="top", fontsize=7, color=V3["hi"])
    ax.text(0.03, 0.02, "toward unknown\nmean (+Δ)", transform=ax.transAxes, ha="left", va="bottom", fontsize=7, color=V3["lo"])
    ax.text(0.55, tip["imagenet_c"]["random"] - 1.1, "20 random\ndirections", ha="center", va="top", fontsize=7, color="#707070")
    y0, y1 = tip["imagenet_c"]["random"], tip["imagenet_c"]["-Delta"]; xb = 1.07
    ax.plot([xb - 0.025, xb, xb, xb - 0.025], [y0, y0, y1, y1], color=V3["ink"], lw=0.7, clip_on=False)
    ax.text(xb + 0.025, (y0 + y1) / 2, f"{D['imagenet_c']:+.1f} vs\nrandom", ha="left", va="center", fontsize=7, color=V3["ink"], linespacing=1.0)
    ax.text(1.04, tip["laion_c"]["-Delta"], "LAION-C", ha="left", va="center", fontsize=7, color=V3["laion"])
    ax.text(1.04, tip["laion_c"]["+Delta"], "LAION-C", ha="left", va="center", fontsize=7, color=V3["laion"])
    ax.axhline(0, color=V3["ctx"], lw=0.5, zorder=0)
    ax.set_xlim(-0.03, 1.0); ax.set_xticks([0, 0.25, 0.5, 1], ["0", "0.25", "0.5", "1"]); ax.set_ylabel("ΔAUROC (pp)")
    ax.set_title("The effect follows the unknown direction")
    return "shift length a (units of ‖Δ‖)"


def _d3(ax, d):
    lab = {}
    for arm, k in (("K2 routed-known", "routed"), ("K2 full batch", "full")):
        q = sorted([r for r in d if r["arm"] == arm], key=lambda r: float(r["ratio"])); x = np.array([100 * float(r["ratio"]) for r in q])
        m = np.array([float(r["dH_mean"]) for r in q]); s = np.array([float(r["dH_std"]) for r in q])
        ax.fill_between(x, m - s, m + s, color=V3[k], alpha=0.2, lw=0); ax.plot(x, m, color=V3[k], lw=1.6, marker=MK[k], ms=3.2, mec="white", mew=0.3)
        lab[k] = (x, m)
    ax.text(25, lab["full"][1][1] + 0.07, "Full batch", ha="center", va="bottom", fontsize=7, color=V3["full"])
    ax.text(25, lab["routed"][1][1] - 0.07, "Routed", ha="center", va="top", fontsize=7, color=V3["routed"])
    ax.annotate("routed ≈ full", xy=(90, lab["routed"][1][-1]), xytext=(66, 0.17), fontsize=7, color=V3["ink"], ha="center",
                arrowprops=dict(arrowstyle="-|>", lw=0.6, color=V3["ink"], shrinkA=1, shrinkB=3, mutation_scale=6))
    ax.axhline(0, color=V3["ctx"], lw=0.6, zorder=0); ax.text(12, 0.02, "no calibration", ha="left", va="bottom", fontsize=7, color=V3["ctx"])
    pr = {float(r["ratio"]): float(r["router_precision_mean"]) for r in d if r["arm"] == "K2 full batch"}
    ax.set_xlim(5, 95); ax.set_ylim(-0.02, max(lab["full"][1]) + 0.2); ax.set_ylabel("ΔH (pp)")
    ax.set_xticks([10, 25, 50, 75, 90], [f"{100 * k:.0f}\n{pr[k]:.0f}" for k in sorted(pr)])
    ax.set_title("Full batch helps at every unknown fraction")
    return "unknown fraction in test batch (%)"


def plt_pad():
    import matplotlib as mpl
    return mpl.rcParams["xtick.major.pad"] + mpl.rcParams["xtick.major.size"]  # = tick-label offset


def figure3(b, c, cs, d, D):
    plt = _style()
    fig = plt.figure(figsize=(7.16, 2.0), layout="constrained"); fig.get_layout_engine().set(w_pad=0.02, h_pad=0.02, wspace=0.05)
    ax = fig.subplots(1, 3, gridspec_kw={"width_ratios": [1, 0.95, 1.2]})
    labs = [_b3(ax[0], b), _c3(ax[1], c, cs, D), _d3(ax[2], d)]
    # one blank line reserved under every x label for the panel letter; panel (c) ticks have two rows, the others one
    for i, (x_, lb) in enumerate(zip(ax, labs)):
        x_.set_xlabel(lb + ("\n\n " if i < 2 else "\n "), linespacing=1.25)
        x_.title.set_fontsize(8); x_.title.set_fontweight("bold")
    fig.canvas.draw(); fig.set_layout_engine("none")
    rd_ = fig.canvas.get_renderer()
    for x_ in ax:  # left-align each finding title with the panel's y label (inside the panel's own column)
        xl = x_.transAxes.inverted().transform((x_.yaxis.label.get_window_extent(rd_).x0, 0))[0]
        x_.title.set_horizontalalignment("left"); x_.title.set_x(xl)
    tl = ax[2].get_xticklabels()[0].get_window_extent(rd_); inv = fig.transFigure.inverted()  # tick "10\n96": row 2 = lower half
    (xf, yf) = inv.transform((tl.x0 - 4, tl.y0 + tl.height / 4))
    fig.text(xf, yf, "precision (%)", ha="right", va="center", fontsize=7, color=V3["ink"])
    ybot = min(x_.xaxis.label.get_window_extent(rd_).y0 for x_ in ax)
    for i, x_ in enumerate(ax):
        bb = x_.get_position(); fig.text((bb.x0 + bb.x1) / 2, fig.transFigure.inverted().transform((0, ybot))[1] + 0.005, f"({'abc'[i]})", ha="center", va="bottom", fontsize=8)
    geo = {f"({'abc'[i]})": [round(v, 4) for v in x_.get_position().bounds] for i, x_ in enumerate(ax)}
    fig.savefig(OUT / "fig2_mechanism_3panel.pdf"); fig.savefig(OUT / "fig2_mechanism_3panel.png", dpi=300); plt.close(fig)
    return geo


def figure(a, b, c, d, D, four=True):
    plt = _style(); n = 4 if four else 3
    fig = plt.figure(figsize=(7.16, 2.0), layout="constrained"); fig.get_layout_engine().set(w_pad=0.02, h_pad=0.02, wspace=0.04)
    ax = fig.subplots(1, n, gridspec_kw={"width_ratios": [1.15, 1, 0.92, 1.35] if four else [1, 0.95, 1.25]})
    fns = ([lambda x: _a(x, a)] if four else []) + [lambda x: _b(x, b), lambda x: _c(x, c, D), lambda x: _d(x, d)]
    for i, (x_, fn) in enumerate(zip(ax, fns)):
        lab = fn(x_); extra = "\n" if i < n - 1 else ""; x_.set_xlabel(f"{lab}\n{extra}({'abcd'[i]})", linespacing=1.25)
    nm = "fig2_mechanism" if four else "fig2_mechanism_3panel"
    fig.savefig(OUT / f"{nm}.pdf"); fig.savefig(OUT / f"{nm}.png", dpi=300); plt.close(fig)


def main():
    DATA.mkdir(parents=True, exist_ok=True)
    b = panel_b(); c = panel_c(); gate = {"b_X1_w1_minus_w0": b[2], "c_C2_D": c[1]}
    gate["r050_ratio_gate"] = json.loads((OUT / "ratio_3seed_gate.json").read_text())
    ok = all(v["pass"] for g in (b[2], c[1]) for v in g.values()) and gate["r050_ratio_gate"]["pass"]
    gate["pass"] = ok; (DATA / "GATES.json").write_text(json.dumps(gate, indent=1, default=lambda o: o.item()) + "\n"); print(json.dumps(gate, indent=1, default=lambda o: o.item()))
    if not ok:
        sys.exit("HARD FAIL: fig2 gate")
    a = panel_a() if "--only3" not in sys.argv else None
    if a:
        print("panel (a) stream:", a[0], "AUROC", a[4])
    d = panel_d(); D = {bn: v["D_recomputed"] for bn, v in c[1].items()}
    if "--only3" not in sys.argv:
        figure(a, b, c, d, D, four=True)
    print("3-panel axes (x0, y0, w, h):", figure3(b, c, panel_c_std(), d, D))


if __name__ == "__main__":
    main()
