r"""Energy-score density (known vs unknown) of the VRDD detection path, Places365 dev stream, seed 1, all 15 domains.
Real data from E:/DOCO_SM/runs/main/places365/PO_LR_ALL/*/outputs.npz -> energy_kde.svg (embedded in VRDD_compact.drawio)."""
import glob, numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde
from scipy.special import logsumexp
from sklearn.metrics import roc_auc_score
S, Y = [], []
for f in sorted(glob.glob("E:/DOCO_SM/runs/main/places365/PO_LR_ALL/*/outputs.npz")):
    d = np.load(f); S.append(logsumexp(d["logits"].astype(np.float32), axis=1)); Y.append(d["labels"] >= 0)
s, k = np.concatenate(S), np.concatenate(Y)
print("domains", len(S), "n", len(s), "known", int(k.sum()), "AUROC", round(100 * roc_auc_score(k, s), 2))
lo, hi = np.percentile(s, [0.05, 99.95]); pad = 0.08 * (hi - lo); x = np.linspace(lo - pad, hi + pad, 500)
plt.rcParams["font.family"] = "DejaVu Sans"
fig, ax = plt.subplots(figsize=(3.0, 0.95), dpi=100)
for m, col, lab in ((~k, "#E0201B", "unknown"), (k, "#2E9B57", "known")):
    y = gaussian_kde(s[m])(x); ax.fill_between(x, y, color=col, alpha=0.38, lw=0); ax.plot(x, y, color=col, lw=1.6)
    i = y.argmax(); ax.text(x[i], y[i] * 1.04, lab, color=col, ha="center", va="bottom", fontsize=8, fontweight="bold")
ax.set_yticks([]); ax.set_xticks([]); [ax.spines[p].set_visible(False) for p in ("top", "right", "left")]
ax.annotate("", xy=(1.0, 0), xytext=(0, 0), xycoords="axes fraction", arrowprops=dict(arrowstyle="-|>", lw=1, color="#333333"))
ax.text(1.0, -0.08, "s(x)", transform=ax.transAxes, ha="right", va="top", fontsize=8)
ax.set_ylim(0, ax.get_ylim()[1] * 1.22)
fig.patch.set_alpha(0); ax.patch.set_alpha(0); fig.tight_layout(pad=0.15)
fig.savefig("energy_kde.svg", transparent=True); fig.savefig("energy_kde.png", dpi=300, transparent=True)
