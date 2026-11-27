"""ICIP PACE main-results figure: ACC vs AUROC per method with H-score iso-curves, (a) ImageNet-C, (b) LAION-C.
Values = Avg. columns of the paper tables (tab:inc / tab:laionc): published baselines (DOCO paper) + local RTX 5080
reproductions (3-seed means). Output: fig_main_scatter.pdf / .png next to this file.
  python -B research_integration/paper_icip/fig_main_scatter.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

OUT = Path(__file__).with_name("fig_main_scatter")
GRAY, BLUE, ORANGE, INK, MUTED = "#8f8d87", "#2a78d6", "#eb6834", "#0b0b0b", "#52514e"

# (method, group, ACC, AUROC, H); group: pub = published, loc = local reproduction, ours
INC = [("Source", "pub", 49.8, 68.0, 56.4), ("Tent", "pub", 22.4, 50.9, 23.8), ("CoTTA", "pub", 49.5, 64.5, 54.8),
       ("EATA", "pub", 52.9, 67.3, 57.8), ("SAR", "pub", 50.4, 61.5, 54.3), ("OSTTA", "pub", 56.2, 61.9, 58.5),
       ("ViDA", "pub", 53.0, 47.9, 48.4), ("UniEnt", "pub", 57.8, 77.0, 65.4), ("STAMP", "pub", 51.9, 73.8, 60.2),
       ("E-COME", "pub", 58.3, 75.5, 65.2), ("S-COME", "pub", 40.9, 63.0, 45.5), ("DPCore", "pub", 54.1, 76.2, 62.6),
       ("DOCO", "pub", 61.5, 82.7, 70.1),
       ("DOCO (repr.)", "loc", 65.02, 83.53, 72.73), ("DINOv2-L", "loc", 62.21, 80.99, 69.91),
       ("DOCO+DINOv2", "loc", 70.28, 85.55, 76.84), ("PACE (ours)", "ours", 70.79, 86.54, 77.57)]
LAI = [("Source", "pub", 16.2, 55.2, 19.1), ("Tent", "pub", 0.3, 50.9, 0.6), ("CoTTA", "pub", 16.1, 53.4, 18.5),
       ("EATA", "pub", 23.1, 57.5, 27.9), ("SAR", "pub", 7.5, 50.8, 9.6), ("OSTTA", "pub", 16.2, 50.4, 17.5),
       ("ViDA", "pub", 2.5, 44.0, 3.9), ("UniEnt", "pub", 23.8, 60.8, 29.3), ("STAMP", "pub", 15.9, 54.8, 19.5),
       ("E-COME", "pub", 15.5, 57.4, 19.9), ("S-COME", "pub", 0.1, 51.0, 0.3), ("DPCore", "pub", 23.1, 61.7, 30.3),
       ("DOCO", "pub", 25.4, 64.9, 32.7),
       ("DOCO (repr.)", "loc", 22.08, 60.37, 30.66), ("DINOv2-L", "loc", 18.72, 58.08, 24.21),
       ("DOCO+DINOv2", "loc", 26.05, 61.96, 33.32), ("PACE (ours)", "ours", 27.40, 64.14, 35.03)]

STYLE = {"pub": dict(c=GRAY, m="o", s=22, z=3), "loc": dict(c=BLUE, m="s", s=24, z=4), "ours": dict(c=ORANGE, m="*", s=110, z=5)}
# label offsets in points (dx, dy) and alignment; tuned after rendering
# label anchor in DATA coordinates (x = AUROC, y = ACC), alignment, leader line
POS_INC = {"PACE (ours)": (84.0, 74.2, "right", 1), "DOCO+DINOv2": (78.5, 69.6, "right", 1),
           "DOCO (repr.)": (78.5, 65.6, "right", 1), "DINOv2-L": (78.5, 62.8, "right", 1),
           "DOCO": (83.6, 61.9, "left", 0), "UniEnt": (77.9, 57.0, "left", 0), "E-COME": (74.7, 59.4, "right", 0),
           "DPCore": (77.0, 53.6, "left", 0), "STAMP": (73.8, 49.2, "center", 0), "EATA": (67.3, 55.3, "center", 0),
           "Source": (68.8, 47.2, "center", 0), "CoTTA": (64.0, 47.0, "center", 0), "SAR": (60.6, 50.4, "right", 0),
           "OSTTA": (61.9, 58.6, "center", 0), "S-COME": (64.0, 40.9, "left", 0), "ViDA": (48.9, 53.0, "left", 0),
           "Tent": (51.9, 22.4, "left", 0)}
POS_LAI = {"PACE (ours)": (63.4, 30.0, "right", 1), "DOCO+DINOv2": (58.9, 27.7, "right", 1),
           "DOCO": (65.6, 27.6, "left", 1), "DPCore": (63.0, 21.6, "left", 1), "UniEnt": (59.7, 25.1, "right", 1),
           "DOCO (repr.)": (60.4, 19.9, "left", 1), "EATA": (56.8, 23.1, "right", 0), "DINOv2-L": (58.8, 17.6, "left", 0),
           "E-COME": (58.1, 14.4, "left", 0), "Source": (55.9, 18.2, "center", 1), "STAMP": (54.6, 13.8, "center", 0),
           "CoTTA": (52.6, 18.2, "center", 0), "OSTTA": (49.6, 16.2, "right", 0), "SAR": (51.6, 7.5, "left", 0),
           "ViDA": (44.8, 2.5, "left", 0), "Tent": (52.0, 1.6, "left", 0), "S-COME": (52.0, -0.5, "left", 0)}


def iso(ax, levels, xlim, ylim):
    U = np.linspace(xlim[0], xlim[1], 400)
    for h in levels:
        with np.errstate(divide="ignore", invalid="ignore"):
            A = h * U / (2 * U - h)
        ok = (A >= ylim[0]) & (A <= ylim[1]) & (2 * U > h)
        ax.plot(U[ok], A[ok], color="#d9d8d4", lw=0.7, zorder=1)
        if ok.any():
            i = np.flatnonzero(ok)[-1]
            ax.text(U[i], A[i], f"H={h}", fontsize=5.5, color=MUTED, ha="right", va="bottom", zorder=2)


def panel(ax, data, off, title, xlim, ylim, levels):
    iso(ax, levels, xlim, ylim)
    for name, g, acc, auc, h in data:
        st = STYLE[g]
        ax.scatter(auc, acc, c=st["c"], marker=st["m"], s=st["s"], zorder=st["z"], edgecolors="white", linewidths=0.6)
        tx, ty, ha, lead = off[name]
        bold = g == "ours"
        ax.annotate(name, (auc, acc), xytext=(tx, ty), textcoords="data", fontsize=6.2 if not bold else 6.8,
                    ha=ha, va="center", color=INK if g != "pub" else MUTED, fontweight="bold" if bold else "normal",
                    zorder=6, arrowprops=dict(arrowstyle="-", color="#bdbbb5", lw=0.5, shrinkA=1, shrinkB=3) if lead else None)
    ax.set_xlim(*xlim); ax.set_ylim(*ylim)
    ax.set_xlabel("AUROC (%)", fontsize=7.5); ax.set_ylabel("ACC (%)", fontsize=7.5)
    ax.set_title(title, fontsize=8, loc="left")
    ax.tick_params(labelsize=6.5, length=2, color="#bdbbb5")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bdbbb5"); ax.spines[s].set_linewidth(0.6)


def main():
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "mathtext.fontset": "stix"})
    fig, axs = plt.subplots(1, 2, figsize=(7.16, 2.55))
    panel(axs[0], INC, POS_INC, "(a) ImageNet-C", (45, 90), (18, 75), [30, 40, 50, 60, 70, 75, 80])
    panel(axs[1], LAI, POS_LAI, "(b) LAION-C", (42, 68), (-1, 31), [10, 20, 25, 30, 35])
    hs = [plt.Line2D([], [], ls="", marker=STYLE[g]["m"], color=STYLE[g]["c"], markersize=ms, label=lb)
          for g, lb, ms in (("pub", "Reported baselines (DOCO paper)", 5), ("loc", "Our reproduction (RTX 5080, 3 seeds)", 5),
                            ("ours", "PACE (ours)", 9))]
    hs.append(plt.Line2D([], [], color="#d9d8d4", lw=0.9, label="H-score iso-curve"))
    fig.legend(handles=hs, loc="upper center", ncol=4, fontsize=6.5, frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.92), w_pad=1.5)
    fig.savefig(OUT.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(OUT.with_suffix(".png"), dpi=300, bbox_inches="tight")


if __name__ == "__main__":
    main()
