"""CK2 granularity sweep (PILOT_CK2_KSWEEP.md). CPU only, RTX 3060 IN-C stored logits; labels used on purpose (oracle).
  <doco python> -B -m research_integration.strong_method.diag.ck2_k_sweep > logs/ck2_k_sweep.md
Same data path, K2, features, fusion and units as pilot_ck2_id.analyze Q2; only the number of class groups varies.
"""
from __future__ import annotations

import json
import sys

import numpy as np

from research_integration.strong_method.diag.pilot_ck2_id import (CACHE, DINO, KEYS, REPO, RUNS, ST, TAGS, img_key,
                                                                    paths)

KS = [2, 4, 8, 16, 32, 64, 128, 256]
OUT = REPO / "research_integration/strong_method/logs"


def main():
    from scipy.stats import wilcoxon
    from sklearn.cluster import KMeans
    from sklearn.metrics import roc_auc_score
    from research_integration.dual_backbone.final_system import RunningZ, hm, logsm, lse
    from research_integration.strong_method.diag import final_tables_k2 as FK
    K2, W, B, PINV = FK.K2, FK.W, FK.B, FK.PINV
    feat = lambda L: (L.astype(np.float64) - B) @ PINV.T          # noqa: E731
    logit = lambda f: f @ W.T + B                                  # noqa: E731
    cz = np.load(CACHE)
    cidx = {k: i for i, k in enumerate(cz["keys"])}
    Fclean = feat(cz["logits"])
    Wn = W / np.linalg.norm(W, axis=1, keepdims=True)
    GRP = {k: KMeans(k, n_init=20, random_state=0).fit_predict(Wn) for k in KS}
    ARMS = ["base", "O-global"] + [f"O-group{k}" for k in KS] + ["O-class"]
    res = {c: {a: {} for a in ARMS} for c in ("TK", "T")}
    npg = {k: [] for k in KS}                                       # knowns per non-empty group (PO_LR_ALL, per domain)

    def correct(fG, y_kn, d, arm):
        D = d.mean(0)
        if arm == "O-global":
            return fG - D
        c_hat = logit(fG).argmax(1)
        if arm == "O-class":
            cs, inv, cnt = np.unique(y_kn, return_inverse=True, return_counts=True)
            S = np.zeros((len(cs), d.shape[1])); np.add.at(S, inv, d)
            tab = np.tile(D, (1000, 1)); tab[cs] = S / cnt[:, None]
            return fG - tab[c_hat]
        k = int(arm[len("O-group"):]); grp = GRP[k]
        g_kn = grp[y_kn]; tab = np.tile(D, (k, 1))
        for g in np.unique(g_kn):
            tab[g] = d[g_kn == g].mean(0)
        return fG - tab[grp[c_hat]]

    for st in ST:
        for sd in (1, 2, 3):
            kL, kA = K2(), K2()
            zz = {a: (RunningZ(), RunningZ()) for a in ARMS}
            for k in KEYS:
                r = lambda arm: np.load(RUNS / TAGS[sd] / st / arm / k / "outputs.npz")  # noqa: E731
                zL, zA = r("PO_LR"), r("PO_LR_ALL")
                y = zL["labels"]; assert np.array_equal(zA["labels"], y)
                kn = y >= 0
                ci = np.array([cidx[img_key(p)] for p in paths(st, k)[kn]])
                Ld = np.load(DINO / st / f"{k}.npz")["logits"]
                GL, GA = kL(zL["logits"]), kA(zA["logits"])
                fGL, fGA = feat(GL), feat(GA)
                dA, dL = fGA[kn] - Fclean[ci], fGL[kn] - Fclean[ci]
                yk = y[kn]
                for kk in KS:
                    npg[kk].append(float(np.bincount(GRP[kk][yk]).astype(float)[np.bincount(GRP[kk][yk]) > 0].mean()))
                lpd, ed = logsm(Ld), lse(Ld)
                for a in ARMS:
                    if a == "base":
                        L2, A2 = GL, GA
                    else:
                        L2, A2 = logit(correct(fGL, yk, dL, a)), logit(correct(fGA, yk, dA, a))
                    for cfg in ("TK", "T"):
                        if cfg == "TK":
                            cls, sc = logsm(L2), lse(A2)
                        else:
                            cls = (logsm(L2) + lpd) / 2
                            sc = zz[a][0](lse(A2)) + zz[a][1](ed)
                        acc = float((cls.argmax(1)[kn] == y[kn]).mean())
                        auc = float(roc_auc_score(kn, sc))
                        res[cfg][a].setdefault((st, k), []).append((100 * acc, 100 * auc, 100 * hm(acc, auc)))
            print(f"{st} s{sd} done", file=sys.stderr, flush=True)

    agg = {(c, a): np.array([np.mean(v, 0) for _, v in sorted(res[c][a].items())]) for c in res for a in ARMS}
    P = print
    P("# CK2 granularity sweep (PILOT_CK2_KSWEEP.md), RTX 3060 IN-C, seeds 1-3, ratio 0.50\n")
    ref = {("T", "base"): 77.90, ("T", "O-global"): 77.71, ("T", "O-group16"): 77.77, ("T", "O-class"): 76.72,
           ("TK", "base"): 74.78, ("TK", "O-global"): 74.45, ("TK", "O-group16"): 74.51, ("TK", "O-class"): 72.02}
    gate = {f"{c} {a}": (round(float(agg[(c, a)][:, 2].mean()), 2), v) for (c, a), v in ref.items()}
    ok = all(abs(x - v) < 0.005 for x, v in gate.values())
    P("## Gate (reproduce PILOT_CK2_ID Q2 H)\n")
    for n, (x, v) in gate.items():
        P(f"- {n}: {x:.2f} (ref {v:.2f})")
    P(f"\n**Gate {'PASS' if ok else 'FAIL'}**\n")
    if not ok:
        return
    out = {"ks": [1] + KS + [1000], "npg": {k: float(np.mean(v)) for k, v in npg.items()}}
    for cfg in ("T", "TK"):
        P(f"## {cfg} ({'TRIADE+DINOv2+K2' if cfg == 'T' else 'TRIADE+K2, no DINOv2'})\n")
        P("| arm | k | knowns / group | ACC | AUROC | H | dH vs base | wins | p | dAUROC vs base | dH vs O-global | wins |")
        P("|---|---|---|---|---|---|---|---|---|---|---|---|")
        rows = []
        for a in ARMS[1:]:
            k = 1 if a == "O-global" else 1000 if a == "O-class" else int(a[len("O-group"):])
            u = agg[(cfg, a)]; db = u - agg[(cfg, "base")]; dg = u - agg[(cfg, "O-global")]
            p = wilcoxon(db[:, 2])[1] if np.any(db[:, 2] != 0) else 1.0
            n = "~5000" if k == 1 else "~5" if k == 1000 else f"{out['npg'][k]:.0f}"
            P(f"| {a} | {k} | {n} | {u[:, 0].mean():.2f} | {u[:, 1].mean():.2f} | {u[:, 2].mean():.2f} | "
              f"{db[:, 2].mean():+.2f} | {(db[:, 2] > 0).sum()}/90 | {p:.1e} | {db[:, 1].mean():+.2f} | "
              f"{dg[:, 2].mean():+.2f} | {(dg[:, 2] > 0).sum()}/90 |")
            rows.append({"arm": a, "k": k, "ACC": u[:, 0].mean(), "AUROC": u[:, 1].mean(), "H": u[:, 2].mean(),
                         "dH_base": db[:, 2].mean(), "wins_base": int((db[:, 2] > 0).sum()), "dAUROC_base": db[:, 1].mean(),
                         "dACC_base": db[:, 0].mean(), "dH_global": dg[:, 2].mean(), "p_base": float(p)})
        b = agg[(cfg, "base")]
        P(f"\nbase: ACC {b[:, 0].mean():.2f} AUROC {b[:, 1].mean():.2f} H {b[:, 2].mean():.2f}\n")
        out[cfg] = rows
    best = max(out["T"], key=lambda r: r["dH_base"])
    helps = best["dH_base"] > 0 and best["wins_base"] >= 60
    P(f"## Reading (pre-stated)\nBest k on T: {best['k']} (dH vs base {best['dH_base']:+.2f}, {best['wins_base']}/90) -> "
      f"**{'an intermediate k helps' if helps else 'no granularity beats global K2'}**")
    json.dump(out, open(OUT / "ck2_k_sweep.json", "w"), indent=1)


if __name__ == "__main__":
    main()
