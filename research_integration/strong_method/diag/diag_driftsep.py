"""DIAG_DRIFTSEP (PILOT_DRIFTSEP.md, frozen): drift to the clean source and class separation. CPU, stored logits, descriptive.
  python -B -m research_integration.strong_method.diag.diag_driftsep > research_integration/strong_method/logs/diag_driftsep.md
"""
from __future__ import annotations

import json
import sys

import numpy as np
from scipy.stats import spearmanr, wilcoxon

from research_integration.strong_method.diag import final_tables_k2 as FK
from research_integration.strong_method.diag.pilot_ck2_id import CACHE, KEYS, P1, REPO, RUNS, ST, TAGS, img_key, paths

W, B, PINV = FK.W, FK.B, FK.PINV
feat = lambda L: (L.astype(np.float64) - B) @ PINV.T  # noqa: E731
M = ["DOCO†", "V", "A", "K2(V)", "K2(A)"]
LOG = REPO / "research_integration/strong_method/logs"


def r_cls(f, y):
    cls, inv, cnt = np.unique(y, return_inverse=True, return_counts=True)
    keep = cnt[inv] >= 2
    f, inv = f[keep], inv[keep]
    cen = np.zeros((len(cls), f.shape[1])); np.add.at(cen, inv, f)
    n = np.bincount(inv, minlength=len(cls)); ok = n > 0
    cen[ok] /= n[ok, None]
    sw = ((f - cen[inv]) ** 2).sum()
    sb = (n[ok, None] * (cen[ok] - f.mean(0)) ** 2).sum()
    return float(sw / sb)


def s_ku(f, kn):
    a, b = f[kn], f[~kn]
    return float(((a.mean(0) - b.mean(0)) ** 2).sum() / ((a.var(0).sum() + b.var(0).sum()) / 2))


def cka(x, z):
    x = x - x.mean(0); z = z - z.mean(0)
    return float(np.linalg.norm(x.T @ z) ** 2 / (np.linalg.norm(x.T @ x) * np.linalg.norm(z.T @ z)))


def main():
    cz = np.load(CACHE)
    cidx = {k: i for i, k in enumerate(cz["keys"])}
    Fclean = feat(cz["logits"])
    rows = []
    for st in ST:
        for sd in (1, 2, 3):
            kV, kA = FK.K2(), FK.K2()
            for di, k in enumerate(KEYS):
                r = lambda arm: np.load(RUNS / TAGS[sd] / st / arm / k / "outputs.npz")  # noqa: E731
                zV, zA = r("PO_LR"), r("PO_LR_ALL")
                zD = np.load(P1 / st / "domains" / k / "samples.npz") if sd == 1 else r("A0")
                y = zV["labels"]
                assert np.array_equal(zA["labels"], y) and np.array_equal(zD["labels"], y)
                kn = y >= 0
                L = {"DOCO†": zD["logits"], "V": zV["logits"], "A": zA["logits"], "K2(V)": kV(zV["logits"]),
                     "K2(A)": kA(zA["logits"])}
                if sd == 1:
                    ci = np.array([cidx[img_key(p)] for p in paths(st, k)[kn]])
                    fc = Fclean[ci]; pc = cz["logits"][ci].argmax(1)
                    rc = r_cls(fc, y[kn])
                for m in M:
                    f = feat(L[m])
                    row = dict(st=st, sd=sd, di=di, k=k, m=m, acc=100 * float((L[m].argmax(1)[kn] == y[kn]).mean()),
                               R_cls=r_cls(f[kn], y[kn]), S_ku=s_ku(f, kn))
                    if sd == 1:
                        fk = f[kn]
                        cs = (fk * fc).sum(1) / (np.linalg.norm(fk, axis=1) * np.linalg.norm(fc, axis=1))
                        row.update(cos=float(cs.mean()), cka=cka(fk, fc), agree=100 * float((L[m].argmax(1)[kn] == pc).mean()),
                                   R_clean=rc, acc_clean=100 * float((pc == y[kn]).mean()))
                    rows.append(row)
            print(f"{st} s{sd} done", file=sys.stderr, flush=True)
    json.dump(rows, open(LOG / "diag_driftsep.json", "w"), indent=0)
    report(rows)


def sel(rows, **kw):
    return [r for r in rows if all(r[a] == b for a, b in kw.items())]


def report(rows):
    P = print
    s1 = sel(rows, sd=1)
    P("# DIAG_DRIFTSEP (PILOT_DRIFTSEP.md), RTX 3060 stored logits, identification only (not paper numbers)\n")
    P("## T1. Drift to the clean source (seed 1, 90 units, knowns; mean over units)\n")
    P("| Method | ACC | cos to clean source | CKA | agree with clean source pred (%) | R_cls | S_ku |")
    P("|---|---|---|---|---|---|---|")
    for m in M:
        u = sel(s1, m=m)
        P(f"| {m} | {np.mean([r['acc'] for r in u]):.2f} | {np.mean([r['cos'] for r in u]):.4f} | "
          f"{np.mean([r['cka'] for r in u]):.4f} | {np.mean([r['agree'] for r in u]):.2f} | "
          f"{np.mean([r['R_cls'] for r in u]):.4f} | {np.mean([r['S_ku'] for r in u]):.4f} |")
    u = sel(s1, m="V")
    P(f"| clean source (same knowns) | {np.mean([r['acc_clean'] for r in u]):.2f} | 1 | 1 | 100 | "
      f"{np.mean([r['R_clean'] for r in u]):.4f} | - |")

    P("\n## T2. Separation, seeds 1-3 (270 units; mean ± SD over the 3 seed means)\n")
    P("| Method | ACC | R_cls (lower = better) | S_ku (higher = better) |"); P("|---|---|---|---|")
    for m in M:
        per = [[np.mean([r[q] for r in sel(rows, m=m, sd=s)]) for s in (1, 2, 3)] for q in ("acc", "R_cls", "S_ku")]
        P("| " + m + " | " + " | ".join(f"{np.mean(v):.4f} ± {np.std(v, ddof=1):.4f}" for v in per) + " |")

    P("\n## Q1. R_cls(method) > R_cls(clean) per unit (seed 1)\n")
    for m in M:
        u = sel(s1, m=m)
        P(f"- {m}: {sum(r['R_cls'] > r['R_clean'] for r in u)}/90 units above the clean source")

    P("\n## Q2. Spearman R_cls vs ACC across the 90 seed-1 units\n")
    for m in M:
        u = sel(s1, m=m)
        rho = spearmanr([r["R_cls"] for r in u], [r["acc"] for r in u])
        P(f"- {m}: rho {rho.statistic:+.3f} (p {rho.pvalue:.1e})")
    u = sel(s1, m="V")
    rho = spearmanr([r["R_cls"] / r["R_clean"] for r in u], [r["acc_clean"] - r["acc"] for r in u])
    P(f"- V, R_cls / R_clean vs ACC loss to the clean source: rho {rho.statistic:+.3f} (p {rho.pvalue:.1e})")

    P("\n## Q3. Paired differences over 270 units (wins = units with the better direction)\n")
    for a, b in (("K2(V)", "V"), ("K2(A)", "A"), ("V", "DOCO†"), ("A", "V")):
        for q, better in (("R_cls", -1), ("S_ku", 1)):
            d = np.array([x[q] - z[q] for x, z in zip(sel(rows, m=a), sel(rows, m=b))])
            p = wilcoxon(d).pvalue if np.any(d) else 1.0
            P(f"- {a} - {b}, {q}: mean {d.mean():+.4f}, better in {(better * d > 0).sum()}/270, Wilcoxon p {p:.1e}")

    P("\n## Q4. cos to clean source along the domain index (seed 1, mean over 6 streams)\n")
    P("| Method | " + " | ".join(str(i) for i in range(15)) + " | slope per domain |")
    P("|---|" + "---|" * 16)
    for m in M:
        c = [np.mean([r["cos"] for r in sel(s1, m=m, di=i)]) for i in range(15)]
        P(f"| {m} | " + " | ".join(f"{v:.3f}" for v in c) + f" | {np.polyfit(range(15), c, 1)[0]:+.4f} |")
    P("\nThe corruption changes at every domain, so the curve mixes corruption difficulty with drift; read the gap between "
      "methods at the same index, not the absolute slope.")
    figure(rows)


def figure(rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    col = {"DOCO†": "#8f8d87", "V": "#2a78d6", "A": "#eb6834", "K2(V)": "#1baf7a"}
    INK, MUTED, RULE, GRID = "#0b0b0b", "#52514e", "#bdbbb5", "#e6e5e1"
    s1 = sel(rows, sd=1)
    fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.1))
    for a in ax:
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            a.spines[s].set_color(RULE)
        a.tick_params(labelsize=7, color=RULE, labelcolor=MUTED)
        a.grid(True, color=GRID, lw=0.5); a.set_axisbelow(True)
    for m, c in col.items():
        u = sel(s1, m=m)
        ax[0].scatter(np.mean([r["cos"] for r in u]), np.mean([r["acc"] for r in u]), s=46, color=c, ec="white", lw=1.5,
                      zorder=3)
        ax[0].annotate(m, (np.mean([r["cos"] for r in u]), np.mean([r["acc"] for r in u])), xytext=(-38, 4) if m == "K2(V)" else (5, 3),
                       textcoords="offset points", fontsize=7, color=INK)
        ax[1].plot(range(15), [np.mean([r["cos"] for r in sel(s1, m=m, di=i)]) for i in range(15)], color=c, lw=2,
                   label=m)
        ax[2].scatter([r["R_cls"] for r in u], [r["acc"] for r in u], s=10, color=c, alpha=0.6, lw=0, label=m)
    ax[0].set_xlabel("stability: cos to clean source", fontsize=7.5, color=MUTED)
    ax[0].set_ylabel("plasticity: known ACC (%)", fontsize=7.5, color=MUTED)
    ax[1].set_xlabel("domain index (seed 1, mean of 6 streams)", fontsize=7.5, color=MUTED)
    ax[1].set_ylabel("cos to clean source", fontsize=7.5, color=MUTED)
    ax[2].set_xlabel("R_cls = tr(S_w)/tr(S_b)  (lower = better)", fontsize=7.5, color=MUTED)
    ax[2].set_ylabel("known ACC (%)", fontsize=7.5, color=MUTED)
    ax[1].legend(fontsize=6.5, frameon=False)
    for a, t in zip(ax, ("(a) stability vs plasticity", "(b) consistency along the stream", "(c) separation vs accuracy")):
        a.set_title(t, fontsize=8, loc="left", color=INK)
    fig.tight_layout()
    fig.savefig(LOG / "diag_driftsep.png", dpi=200)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "report":
        report(json.load(open(LOG / "diag_driftsep.json")))
    else:
        main()
