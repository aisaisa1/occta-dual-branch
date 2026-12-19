"""PART 27 report: D1_arms.csv, D1_decomp.csv, RESULTS.json, F27_1_decomp.pdf, F27_2_tokens.pdf. Definitions: PREREG_PART27.md §2."""
from __future__ import annotations

import csv
import json
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

from research_integration.port_5080.part25 import part25_role_ref as P
from research_integration.port_5080.part27.part27_diag import HERE, OUT

M = ("acc", "auroc", "h")
NAME = {"imagenet_c": "IN-C", "laion_c": "LAION-C int 3", "laion_c_i1": "LAION-C int 1"}
CON = {}
for _n, _q in (("B", ""), ("S", "'")):            # B: frozen prompt (primary); S, primed: no-token ViT (secondary)
    for _d in ("", "_noDINO"):
        CON[f"P{_q}{_d}"] = lambda g, n=_n, d=_d: g("B3" + d) - g(n + "1" + d)
        CON[f"I{_q}{_d}"] = lambda g, n=_n, d=_d: (g("B3" + d) - g("B2" + d)) - (g(n + "1" + d) - g(n + "0" + d))
        CON[f"T{_q}{_d}"] = lambda g, n=_n, d=_d: g("B3" + d) - g(n + "0" + d)
    CON[f"{_n}4-{_n}1"] = lambda g, n=_n: g(n + "4") - g(n + "1")
    CON[f"{_n}5-{_n}1"] = lambda g, n=_n: g(n + "5") - g(n + "1")
    CON[f"K_{_n}"] = lambda g, n=_n: g(n + "1") - g(n + "0")
CON |= {"K": lambda g: g("B3") - g("B2"), "K_noDINO": lambda g: g("B3_noDINO") - g("B2_noDINO"),
        "DINO_B3": lambda g: g("B3") - g("B3_noDINO"), "B1-S1": lambda g: g("B1") - g("S1"), "B0-S0": lambda g: g("B0") - g("S0")}


def resample(cl, B=10000, seed=0):
    """Cluster bootstrap weights: same index stream as part20_k2x.boot. cl = cluster id per unit."""
    S = list(dict.fromkeys(cl)); idx = np.random.default_rng(seed).integers(0, len(S), (B, len(S)))
    cnt = np.stack([(idx == i).sum(1) for i in range(len(S))], 1)
    w = cnt[:, [S.index(c) for c in cl]].astype(float)
    return w / w.sum(1, keepdims=True), len(S)


def d1():
    rows = [r for f in sorted((OUT / "d1").glob("*.json")) for r in json.loads(f.read_text())]
    acc = defaultdict(list)
    for r in rows:
        acc[(r["benchmark"], r["split"], r["stream"], r["group"], r["seed"], r["arm"])].append([r[m] for m in M])
    U = {k: np.mean(v, 0) for k, v in acc.items()}
    arms = list(dict.fromkeys(r["arm"] for r in rows)); out, dec, n_cmp = [], [], 0
    for bn, sp in (("imagenet_c", "test"), ("laion_c", "test"), ("laion_c_i1", "heldout"), ("imagenet_c", "dev")):
        for g in ("all", "near", "far"):
            units = sorted({(k[2], k[4]) for k in U if k[:2] == (bn, sp) and (g == "all" or k[3] == g)})
            if not units:
                continue
            get = lambda a: np.array([U[(bn, sp, s, "near" if s in P.NEAR else "far", k, a)] for s, k in units])  # noqa: E731
            have = [a for a in arms if (bn, sp, units[0][0], "near" if units[0][0] in P.NEAR else "far", units[0][1], a) in U]
            for a in have:
                X = get(a); seeds = sorted({k for _, k in units})
                per = np.array([X[[i for i, u in enumerate(units) if u[1] == k]].mean(0) for k in seeds])
                for k, v in list(zip(seeds, per)) + [("mean", X.mean(0)), ("sd_seeds", per.std(0, ddof=1) if len(per) > 1 else [np.nan] * 3)]:
                    out.append({"benchmark": bn, "split": sp, "group": g, "seed": k, "arm": a, "n_units": len(units), **dict(zip(M, v))})
            if sp == "dev":
                continue
            w, nc = resample([s for s, _ in units])
            for c, fn in CON.items():
                try:
                    D = fn(get)
                except KeyError:
                    continue
                b = w @ D; lo, hi = np.percentile(b, [2.5, 97.5], 0); n_cmp += 3
                for j, m in enumerate(M):
                    dec.append({"benchmark": bn, "split": sp, "group": g, "contrast": c, "metric": m, "mean": D[:, j].mean(), "ci_lo": lo[j],
                                "ci_hi": hi[j], "wins": int((D[:, j] > 0).sum()), "n_units": len(units), "n_clusters": nc, "note": ""})
            for lab, p, t in [("s_" + x, x, "T" + x[1:]) for x in ("P", "P_noDINO", "P'", "P'_noDINO")]:
                try:
                    p_, t_ = CON[p](get)[:, 2], CON[t](get)[:, 2]
                except KeyError:
                    continue
                T, bt = t_.mean(), w @ t_; low = float((bt <= .5).mean()); n_cmp += 1
                r = (w @ p_) / bt; ok = T > .5
                dec.append({"benchmark": bn, "split": sp, "group": g, "contrast": lab, "metric": "h", "mean": p_.mean() / T if ok else "",
                            "ci_lo": np.percentile(r, 2.5) if ok else "", "ci_hi": np.percentile(r, 97.5) if ok else "", "n_units": len(units),
                            "n_clusters": nc, "note": ("" if ok else "tidak terdefinisi (T <= 0.5 H); ") + f"resample T<=0.5: {low:.4f}"})
    P.wcsv(HERE / "D1_arms.csv", out); P.wcsv(HERE / "D1_decomp.csv", dec)
    return rows, out, dec, n_cmp


def d2(rows):
    F = list(csv.DictReader(open(HERE / "D2_final.csv"))); T = list(csv.DictReader(open(HERE / "D2_tokens.csv"))); res = {}
    for sp in ("test", "heldout", "dev"):
        for br in "VA":
            for pr in ("saved", "live"):
                X = [r for r in F if (r["split"], r["branch"], r["prompt"]) == (sp, br, pr)]
                col = np.array([float(r["cbar"]) > .9 or float(r["erank"]) < 2 for r in X]); dr = np.array([float(r["drift"]) > 1 for r in X])
                res[f"{sp}|{br}|{pr}"] = {"n": len(X), "C1_share": col.mean(), "C2_share": dr.mean(),
                                          **{k: [float(f([float(r[k]) for r in X])) for f in (np.median, min, max)]
                                             for k in ("cbar", "erank", "drift", "cos_init", "norm_med")}}
    perf = {(r["benchmark"], r["stream"], r["seed"], r["domain"]): r for r in rows if r["arm"] == "B3"}
    rho = defaultdict(list)
    for key in sorted({(r["benchmark"], r["stream"], int(r["seed"])) for r in F if r["split"] == "test"}):
        for br in "VA":
            X = [r for r in T if (r["benchmark"], r["stream"], int(r["seed"]), r["branch"], r["prompt"]) == (*key, br, "saved") and int(r["t"]) > 0]
            for q in ("cbar", "erank"):
                for m in ("h",) if br == "V" else ("auroc", "h"):
                    rho[f"{key[0]}|{br}|{q}~{m}"].append(spearmanr([float(r[q]) for r in X], [perf[(*key, r["domain"])][m] for r in X])[0])
    sp = {k: {"median": float(np.median(v)), "min": float(np.min(v)), "max": float(np.max(v)), "n": len(v)} for k, v in rho.items()}
    return res, sp, T


def figs(dec, T):
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
    col = {"P": "#4269d0", "K": "#d1741a", "I": "#8a8a8a"}
    fig, ax = plt.subplots(1, 2, figsize=(7.16, 2.7), constrained_layout=True)
    for a, m in zip(ax, ("h", "auroc")):
        for i, bn in enumerate(("imagenet_c", "laion_c")):
            for j, c in enumerate(col):
                r = next(r for r in dec if (r["benchmark"], r["group"], r["contrast"], r["metric"]) == (bn, "all", c, m)); x = i + (j - 1) * .26
                a.bar(x, r["mean"], .24, color=col[c], label={"P": "P = B3 − B1 (prompt adaptation)", "K": "K = B3 − B2 (calibration)",
                                                             "I": "I (interaction)"}[c] if i == 0 else None)
                a.errorbar(x, r["mean"], [[r["mean"] - r["ci_lo"]], [r["ci_hi"] - r["mean"]]], color="k", lw=.8, capsize=2)
        a.axhline(0, color="k", lw=.6); a.set_xticks([0, 1], ["IN-C", "LAION-C int 3"]); a.set_ylabel(f"Δ {'H' if m == 'h' else 'AUROC'} (points)")
    fig.legend(*ax[0].get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(.5, 1.), ncols=3, frameon=False, fontsize=7)
    fig.suptitle("Test, mean over streams × seeds; 95% cluster bootstrap over streams", fontsize=7, y=-.02)
    for e in ("pdf", "png"):
        fig.savefig(HERE / f"F27_1_decomp.{e}", dpi=200, bbox_inches="tight")
    fig, ax = plt.subplots(3, 2, figsize=(7.16, 5.2), constrained_layout=True, sharex="col", sharey="row")
    for j, bn in enumerate(("imagenet_c", "laion_c")):
        for i, (q, lab) in enumerate((("cbar", "mean pairwise cosine"), ("erank", "effective rank (1–8)"), ("drift", "‖P−P₀‖ / ‖P₀‖"))):
            a = ax[i, j]
            for br, c in (("V", "#4269d0"), ("A", "#d1741a")):
                S = defaultdict(lambda: defaultdict(list))
                for r in T:
                    if (r["benchmark"], r["branch"], r["prompt"], r["split"]) == (bn, br, "saved", "test"):
                        S[int(r["t"])][r["seed"]].append(float(r[q]))
                x = sorted(S); per = np.array([[np.median(v) for v in S[t].values()] for t in x])
                a.plot(x, np.median(per, 1), color=c, marker="o", ms=2.5, lw=1.3, label=f"branch {br}"); a.fill_between(x, per.min(1), per.max(1), color=c, alpha=.2, lw=0)
            for t in x:
                a.axvline(t, color="0.9", lw=.5, zorder=0)
            if q == "cbar":
                a.axhline(.9, color="k", ls=":", lw=.8)
            if q == "erank":
                a.axhline(2, color="k", ls=":", lw=.8)
            if q == "drift":
                a.axhline(1, color="k", ls=":", lw=.8)
            if j == 0:
                a.set_ylabel(lab)
            if i == 0:
                a.set_title(NAME[bn], fontsize=8)
        ax[2, j].set_xlabel("domain boundary (0 = initial prompt)")
    ax[0, 0].legend(frameon=False)
    for e in ("pdf", "png"):
        fig.savefig(HERE / f"F27_2_tokens.{e}", dpi=200, bbox_inches="tight")


def main():
    rows, arms, dec, n = d1(); res, rho, T = d2(rows); figs(dec, T)
    C1 = {b: res[f"test|{b}|saved"]["C1_share"] for b in "VA"}; C2 = {b: res[f"test|{b}|saved"]["C2_share"] for b in "VA"}
    pick = lambda bn, c, m: next(r for r in dec if (r["benchmark"], r["group"], r["contrast"], r["metric"]) == (bn, "all", c, m))  # noqa: E731
    B2_ = ("imagenet_c", "laion_c"); sP = {b: pick(b, "s_P", "h")["mean"] for b in B2_}; k4 = {b: pick(b, "B5-B1", "auroc") for b in B2_}
    df = all(v != "" for v in sP.values()); k1 = df and max(sP.values()) < .25; k2 = df and min(sP.values()) >= .5
    neg = [b for b in B2_ if k4[b]["mean"] < 0 and k4[b]["ci_hi"] < 0]; pf = lambda x: "PASS" if x else "FAIL"  # noqa: E731
    st = {"K1": pf(k1), "K2": pf(k2), "K3": pf(not k1 and not k2), "K4": "PASS" if len(neg) == 2 else f"MIXED {neg}" if neg else "FAIL",
          "C1": pf(max(C1.values()) >= .5), "C2": pf(max(C2.values()) >= .5)}
    (HERE / "RESULTS.json").write_text(json.dumps({"status": st, "s_P": sP, "C1_share": C1, "C2_share": C2, "n_comparisons": n, "D2": res, "spearman": rho}, indent=1))
    for r in arms:
        if r["seed"] in ("mean",) and r["group"] == "all":
            sd = next(x for x in arms if x["seed"] == "sd_seeds" and all(x[k] == r[k] for k in ("benchmark", "split", "group", "arm")))
            print(f"{r['split']:8}{r['benchmark']:11}{r['arm']:11}" + "  ".join(f"{m} {r[m]:.2f}±{sd[m]:.2f}" for m in M))
    f = lambda x: "-" if x == "" else f"{x:+.3f}"  # noqa: E731
    for r in dec:
        print(r["benchmark"], r["group"], r["contrast"], r["metric"], f(r["mean"]), f"[{f(r['ci_lo'])},{f(r['ci_hi'])}]", r.get("wins", ""), "/", r["n_units"], r["note"])
    print(st, "C1", C1, "C2", C2, "comparisons", n); print(json.dumps(rho, indent=0))
    print("s_P", sP); print("BLOCKED: LAION-C int 1 B0 B1 B4 B5 (no frozen-prompt logits)")
