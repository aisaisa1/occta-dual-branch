"""Figures for PILOT_CCMA.md from logs/ccma_stage{0,1}.json (paper style)."""
import json, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
L = Path(__file__).resolve().parents[1] / "logs"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "font.size": 7.5,
                     "axes.titlesize": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
                     "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "axes.unicode_minus": True})
z = json.load(open(L / "ccma_stage0.json")); R = z["r"]
fig, ax = plt.subplots(1, 2, figsize=(7.16, 2.2))
st = [("orc-q50-k0-joint", r"$q^*$ = 0.50", "#56B4E9", "o", "-"), ("orc-q75-k0-joint", r"$q^*$ = 0.75", "#0072B2", "s", "-"),
      ("orc-q100-k0-joint", r"$q^*$ = 1.00", "#D55E00", "D", "-"), ("orc-q100-k32-joint", r"$q^*$ = 1.00, $\kappa$ = 32", "#D55E00", "D", "--"),
      ("none", "No calibration", "#7f7f7f", "x", ":")]
for a, lab, c, m, ls in st:
    for j, key in enumerate(("dH", "dAUROC")):
        ax[j].plot([100 * r for r in R], [z[f"PACE/{r}/{a}"][key] for r in R], marker=m, ms=3.2, lw=1.1, ls=ls, color=c,
                   label=lab, mfc="white" if "orc" in a else c)
for j, t in enumerate((r"(a) $\Delta$H vs. K2 (PACE)", r"(b) $\Delta$AUROC vs. K2 (PACE)")):
    a = ax[j]; a.axhline(0, color="black", lw=0.6); a.set_title(t, loc="left")
    a.set_xlabel("Unknown share of the test stream r (%)"); a.set_xticks([10, 25, 50, 75, 90])
    a.grid(color="#e6e6e6", lw=0.4); a.set_axisbelow(True)
    a.axvspan(52, 93, color="#f2f2f2", zorder=0, lw=0)
ax[1].text(72, ax[1].get_ylim()[0] * 0.9, "known reduced", ha="center", fontsize=6, color="#666")
ax[0].legend(frameon=False, fontsize=6.3, loc="upper right")
fig.tight_layout(w_pad=1.0)
for ext in ("pdf", "png"):
    fig.savefig(L / f"fig_ccma_stage0.{ext}", dpi=300)
print("ok")
