"""Figure for PILOT_CK2_KSWEEP.md from logs/ck2_k_sweep.json (paper style)."""
import json, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
L = Path(__file__).resolve().parents[1] / "logs"
z = json.load(open(L / "ck2_k_sweep.json"))
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "font.size": 7.5,
                     "axes.titlesize": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
                     "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "axes.unicode_minus": True})
fig, ax = plt.subplots(1, 3, figsize=(7.16, 2.2))
for cfg, nm, col, mk in (("T", "TRIADE+DINOv2+K2", "#0072B2", "o"), ("TK", "TRIADE+K2", "#E69F00", "s")):
    r = z[cfg]; k = [x["k"] for x in r]
    for a, key, t in ((ax[0], "dH_base", r"$\Delta$H"), (ax[1], "dAUROC_base", r"$\Delta$AUROC"), (ax[2], "dACC_base", r"$\Delta$ACC")):
        a.plot(k, [x[key] for x in r], marker=mk, ms=3.2, lw=1.1, color=col, label=nm)
        a.set_title(f"({'abc'[[ax[0], ax[1], ax[2]].index(a)]}) {t} vs. global K2", loc="left")
for a in ax:
    a.set_xscale("log"); a.axhline(0, color="black", lw=0.6)
    a.set_xticks([1, 4, 16, 64, 256, 1000]); a.set_xticklabels(["1", "4", "16", "64", "256", "1000"])
    a.set_xlabel("Class groups k (1 = global, 1000 = per class)")
    a.grid(color="#e6e6e6", lw=0.4); a.set_axisbelow(True)
ax[0].legend(frameon=False, loc="lower left", fontsize=6.8)
fig.tight_layout(w_pad=0.8)
out = Path(sys.argv[1]) if len(sys.argv) > 1 else L
for ext in ("pdf", "png", "svg"):
    fig.savefig(out / f"fig_ck2_k_sweep.{ext}", dpi=300)
print("ok")
