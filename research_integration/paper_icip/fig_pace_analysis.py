"""ICIP PACE component/mechanism figure (2x2):
 (a) leave-one-out drop in ACC / AUROC from the full PACE (factorial_ablation.csv cells, RTX 5080, 3 seeds, 6 OOD);
 (b) ImageNet-C H-score vs. wall time per domain (branch_efficiency.csv; H from factorial / Part 2 tables, RTX 5080);
 (c) population used for the K2 moments, dAUROC vs. no K2 (population_ablation.csv, avg over 6 OOD, RTX 5080);
 (d) unknown-ratio sensitivity of K2, adaptation re-run at each ratio (5080 E5A, seed 1, exploratory).
Numbers are copied from those files (paths below); no machine is mixed inside a panel.
  python -B research_integration/paper_icip/fig_pace_analysis.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

OUT = Path(__file__).with_name("fig_pace_analysis")
BLUE, AQUA, ORANGE, GRAY = "#2a78d6", "#1baf7a", "#eb6834", "#8f8d87"
INK, MUTED, RULE, GRID = "#0b0b0b", "#52514e", "#bdbbb5", "#e6e5e1"

# (a) full PACE = A111; w/o F = A011, w/o K2 = A101, w/o DINO-cls = A110 + DINO-det (ablation row 5), w/o DINO-det = row 4
FULL = {"inc": (70.79, 86.54), "lai": (27.40, 64.14)}
LOO = [("F", {"inc": (70.36, 86.23), "lai": (26.26, 62.15)}),
       ("K2", {"inc": (70.70, 85.70), "lai": (27.27, 63.97)}),
       ("DINOv2 (cls)", {"inc": (66.32, 86.54), "lai": (24.63, 64.14)}),
       ("DINOv2 (det)", {"inc": (70.79, 85.11), "lai": (27.40, 63.99)})]
# (b) ImageNet-C: (label, s/domain, H, family, has DINOv2)
EFF = [("DOCO+P1", 103.9, 72.73, "base", 0), ("PACE w/o DINOv2", 105.5, 74.20, "ours", 0),
       ("Two-branch", 242.1, 74.42, "base", 0), ("DOCO+P1+DINOv2", 165.6, 76.84, "base", 1),
       ("PACE", 167.2, 77.57, "ours", 1), ("Two-branch+K2+DINOv2", 303.9, 77.64, "base", 1)]
# (c) AUROC per arm (avg of 6 OOD); P0 = no K2
POP0 = {"inc": 83.39, "lai": 63.25}
POP = [("All target (PACE)", 85.11, 63.99, 0), ("Routed known", 84.25, 63.92, 0), ("Routed rejected", 85.20, 63.75, 0),
       ("Random, N matched", 85.03, 63.85, 0), ("True known", 80.59, 57.94, 1), ("True unknown", 87.61, 68.36, 1)]
# (d) 5080 E5A (TIER2_REPORT.md, e5a_summary.csv; seed 1, exploratory): adaptation re-run natively at each unknown ratio,
#     no DINOv2 logits exist for r 0.10 / 0.25 -> F / K2 rows only. dH vs F; CI95 = cluster bootstrap over 6 OOD streams.
R = [0.10, 0.25, 0.50]
DH_ALL = [0.741, 0.835, 0.730]; CI_ALL = [(0.609, 0.853), (0.591, 1.058), (0.479, 0.943)]
DH_RK = [71.9818 - 71.6698, 73.1085 - 72.7795, 73.8739 - 73.4839]


def style(ax, xgrid=False, ygrid=True):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(RULE); ax.spines[s].set_linewidth(0.6)
    ax.tick_params(labelsize=6.5, length=2, color=RULE, labelcolor=MUTED)
    if ygrid:
        ax.yaxis.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True)
    if xgrid:
        ax.xaxis.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True)


def title(ax, t):
    ax.set_title(t, fontsize=7.8, loc="left", color=INK, pad=4)


def panel_a(ax):
    n = len(LOO); y = np.arange(n)[::-1].astype(float); h = 0.18
    bars = [("ACC", 0, "inc", BLUE, ""), ("ACC", 0, "lai", BLUE, "////"),
            ("AUROC", 1, "inc", AQUA, ""), ("AUROC", 1, "lai", AQUA, "////")]
    for j, (_, mi, b, c, hatch) in enumerate(bars):
        off = (1.5 - j) * h
        for i, (_, v) in enumerate(LOO):
            d = FULL[b][mi] - v[b][mi]
            yy = y[i] + off
            if abs(d) < 1e-9:
                continue                                 # component does not touch this metric (0 by construction)
            ax.barh(yy, d, height=h * 0.86, color=c if not hatch else "white", edgecolor=c, hatch=hatch, lw=0.6)
            ax.text(d + 0.06, yy, f"{d:.2f}", fontsize=5, color=MUTED, va="center")
    ax.set_yticks(y); ax.set_yticklabels([f"w/o {k}" for k, _ in LOO], fontsize=6.8, color=INK)
    ax.set_xlim(0, 5.2); ax.set_xlabel("Drop vs. full PACE (pp)", fontsize=7)
    ax.axvline(0, color=RULE, lw=0.6)
    style(ax, xgrid=True, ygrid=False)
    hs = [plt.Rectangle((0, 0), 1, 1, fc=BLUE, ec=BLUE, lw=0.6, label="ACC"),
          plt.Rectangle((0, 0), 1, 1, fc=AQUA, ec=AQUA, lw=0.6, label="AUROC"),
          plt.Rectangle((0, 0), 1, 1, fc="#7a7975", ec="#7a7975", lw=0.6, label="ImageNet-C"),
          plt.Rectangle((0, 0), 1, 1, fc="white", ec="#7a7975", hatch="////", lw=0.6, label="LAION-C")]
    ax.legend(handles=hs, fontsize=5.8, frameon=False, loc="lower right", ncol=2, handlelength=1.4, columnspacing=0.8)
    title(ax, "(a) Component removal")


def panel_b(ax):
    pts = sorted([(t, hh) for _, t, hh, _, _ in EFF])
    fr, best = [], -1
    for t, hh in pts:                                   # Pareto frontier (less time, more H)
        if hh > best:
            fr.append((t, hh)); best = hh
    ax.plot(*zip(*fr), color=RULE, lw=0.8, ls="--", zorder=1)
    lab = {"DOCO+P1": (112, 72.35, "left"), "PACE w/o DINOv2": (112, 74.55, "left"),
           "Two-branch": (242, 73.85, "center"), "DOCO+P1+DINOv2": (172, 76.35, "left"),
           "PACE": (160, 77.95, "right"), "Two-branch+K2+DINOv2": (300, 77.05, "right")}
    for name, t, hh, fam, dino in EFF:
        c = ORANGE if fam == "ours" else GRAY
        m = ("*" if fam == "ours" else "s") if dino else ("P" if fam == "ours" else "o")
        ax.scatter(t, hh, c=c, marker=m, s=90 if m == "*" else 30, edgecolors="white", linewidths=0.6, zorder=3)
        x, yy, ha = lab[name]
        ax.text(x, yy, name, fontsize=6, ha=ha, va="center", color=INK if fam == "ours" else MUTED,
                fontweight="bold" if name == "PACE" else "normal")
    ax.annotate("", xy=(303.9, 78.35), xytext=(167.2, 78.35),
                arrowprops=dict(arrowstyle="<->", color=MUTED, lw=0.6))
    ax.text(235, 78.55, r"1.8$\times$ time, +0.07 H", fontsize=5.8, ha="center", color=MUTED)
    ax.set_xlim(85, 325); ax.set_ylim(71.8, 79.2)
    ax.set_xlabel("Wall time per domain (s)", fontsize=7); ax.set_ylabel("H-score, ImageNet-C (%)", fontsize=7)
    style(ax)
    title(ax, "(b) Accuracy–cost trade-off")


def panel_c(ax):
    n = len(POP); y = np.arange(n)[::-1].astype(float)
    ax.axvspan(-6.2, 6.2, ymin=0, ymax=2 / n - 0.03, color="#f3f2ef", zorder=0)
    ax.axvline(0, color=RULE, lw=0.7)
    for i, (name, a_inc, a_lai, orc) in enumerate(POP):
        di, dl = a_inc - POP0["inc"], a_lai - POP0["lai"]
        ax.plot([di, dl], [y[i], y[i]], color=GRID, lw=1.6, zorder=1)
        ax.scatter(di, y[i], s=26, c=BLUE, marker="o", edgecolors="white", linewidths=0.6, zorder=3)
        ax.scatter(dl, y[i], s=26, c=AQUA, marker="D", edgecolors="white", linewidths=0.6, zorder=3)
    ax.set_yticks(y)
    ax.set_yticklabels([p[0] for p in POP], fontsize=6.6)
    for t, p in zip(ax.get_yticklabels(), POP):
        t.set_color(MUTED if p[3] else INK); t.set_fontstyle("italic" if p[3] else "normal")
        if p[0].startswith("All"):
            t.set_fontweight("bold")
    ax.text(5.9, y[-1] + 0.55, "oracle (labels)", fontsize=5.6, color=MUTED, ha="right", style="italic")
    ax.set_xlim(-6.2, 6.2); ax.set_ylim(y[-1] - 0.6, y[0] + 0.6)
    ax.set_xlabel(r"$\Delta$AUROC vs. no calibration (pp)", fontsize=7)
    hs = [plt.Line2D([], [], ls="", marker="o", color=BLUE, markersize=4.5, label="ImageNet-C"),
          plt.Line2D([], [], ls="", marker="D", color=AQUA, markersize=4, label="LAION-C")]
    ax.legend(handles=hs, fontsize=5.8, frameon=False, loc="upper left", handletextpad=0.3)
    style(ax, xgrid=True, ygrid=False)
    title(ax, "(c) Population for calibration statistics")


def panel_d(ax):
    ax.axhline(0, color=RULE, lw=0.7)
    lo = [DH_ALL[i] - CI_ALL[i][0] for i in range(len(R))]; hi = [CI_ALL[i][1] - DH_ALL[i] for i in range(len(R))]
    ax.plot(R, DH_RK, color=BLUE, lw=1.4, ls="--", zorder=2)
    ax.scatter(R, DH_RK, c=BLUE, marker="o", s=20, edgecolors="white", linewidths=0.6, zorder=3)
    ax.errorbar(R, DH_ALL, yerr=[lo, hi], color=ORANGE, lw=1.6, capsize=2.5, capthick=0.8, elinewidth=0.8, zorder=4)
    ax.scatter(R, DH_ALL, c=ORANGE, marker="D", s=22, edgecolors="white", linewidths=0.6, zorder=5)
    ax.text(0.515, DH_ALL[-1] + 0.02, "all target (PACE w/o DINOv2)", fontsize=6, color=INK, fontweight="bold", va="center")
    ax.text(0.515, DH_RK[-1], "routed known", fontsize=6, color=INK, va="center")
    ax.set_xticks(R); ax.set_xticklabels([f"{int(r * 100)}%" for r in R])
    ax.set_xlim(0.04, 0.78); ax.set_ylim(-0.1, 1.15)
    ax.set_xlabel("Unknown proportion in the stream", fontsize=7)
    ax.set_ylabel(r"$\Delta$H from K2 (pp)", fontsize=7)
    style(ax)
    title(ax, "(d) Sensitivity to unknown proportion")


def main():
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
                         "mathtext.fontset": "stix", "hatch.linewidth": 0.5})
    fig, axs = plt.subplots(2, 2, figsize=(7.16, 4.6))
    panel_a(axs[0, 0]); panel_b(axs[0, 1]); panel_c(axs[1, 0]); panel_d(axs[1, 1])
    fig.tight_layout(h_pad=1.6, w_pad=2.0)
    fig.savefig(OUT.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(OUT.with_suffix(".png"), dpi=300, bbox_inches="tight")


if __name__ == "__main__":
    main()
