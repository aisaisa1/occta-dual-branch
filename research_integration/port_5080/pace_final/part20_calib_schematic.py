"""IJCNN schematic FIGURE/calib_schematic.pdf (1.7 x 1.6 in). Illustration only, no measured data: the point clouds are drawn
from fixed 2-D Gaussians (seed 0). K2 moves the center of its reference population onto the source mean mu_S, where the
softmax is close to uniform. Left: known reference (the known cloud is pulled to mu_S). Right: unknown reference (the unknown
cloud is pulled to mu_S). Colors follow fig2_mechanism_3panel: known-only reference #D55E00, unknown-only reference #009E73.
  python -B -m research_integration.port_5080.pace_final.part20_calib_schematic
"""
from __future__ import annotations

import numpy as np

from research_integration.port_5080.pace_final import part20_k2x as X
from research_integration.port_5080.pace_final.part20_fig2_mechanism import V3, _style

OUT = X.MIR / "FIGURE"
MU_K, MU_U, MU_S = np.array([0.30, 0.62]), np.array([0.72, 0.62]), np.array([0.50, 0.17])


def main():
    plt = _style(); rng = np.random.default_rng(0)
    K = MU_K + 0.075 * rng.standard_normal((22, 2)); U = MU_U + 0.075 * rng.standard_normal((22, 2))
    fig = plt.figure(figsize=(1.7, 1.6), layout="constrained"); fig.get_layout_engine().set(w_pad=0.01, h_pad=0.01, wspace=0.02)
    ax = fig.subplots(1, 2)
    for i, (x_, nm, c, ref, mk) in enumerate(((ax[0], "known\nreference", V3["lo"], MU_K, "^"), (ax[1], "unknown\nreference", V3["hi"], MU_U, "D"))):
        x_.scatter(K[:, 0], K[:, 1], s=4, color=V3["ink"], lw=0, zorder=2)
        x_.scatter(U[:, 0], U[:, 1], s=5, facecolor="none", edgecolor=V3["laion"], lw=0.5, zorder=2)
        x_.plot(*ref, mk, color=c, ms=4.2, mec="white", mew=0.4, zorder=4)
        x_.annotate("", xy=MU_S, xytext=ref, arrowprops=dict(arrowstyle="-|>", lw=0.8, color=c, shrinkA=3, shrinkB=3, mutation_scale=6), zorder=3)
        x_.plot(*MU_S, "o", ms=4.0, mfc="white", mec=V3["ink"], mew=0.8, zorder=5)
        x_.text(MU_S[0], MU_S[1] - 0.07, "μ$_S$", ha="center", va="top", fontsize=7, color=V3["ink"])
        x_.set_title(nm, fontsize=7, fontweight="bold", color=c, linespacing=1.0)
        if i == 0:
            x_.text(MU_K[0] - 0.02, MU_K[1] + 0.24, "known", ha="center", va="bottom", fontsize=7, color=V3["ink"])
            x_.text(MU_U[0] + 0.02, MU_U[1] + 0.24, "unknown", ha="center", va="bottom", fontsize=7, color=V3["laion"])
        x_.set_xlim(0, 1); x_.set_ylim(-0.08, 1.08); x_.set_xticks([]); x_.set_yticks([])
        for s in x_.spines.values():
            s.set_visible(True); s.set_linewidth(0.5); s.set_color(V3["ctx"])
    fig.supxlabel("reference center → μ$_S$\n(μ$_S$: near-uniform softmax)", fontsize=7, color=V3["ink"], linespacing=1.1)
    md = {"Subject": "Schematic (illustration, no measured data): K2 moves the reference center to mu_S"}
    fig.savefig(OUT / "calib_schematic.pdf", metadata=md); fig.savefig(OUT / "calib_schematic.png", dpi=300); plt.close(fig)


if __name__ == "__main__":
    main()
