"""DSA stage 0 (PILOT_DSA0.md, frozen): head-derived discriminative subspace, oracle ceiling + mechanism. CPU, 3060 logits.
  python -B -m research_integration.strong_method.diag.pilot_dsa0 > research_integration/strong_method/logs/pilot_dsa0.md
"""
from __future__ import annotations

import json
import sys

import numpy as np
from scipy.stats import spearmanr, wilcoxon
from sklearn.metrics import roc_auc_score

from research_integration.dual_backbone.final_system import RunningZ, hm, logsm, lse
from research_integration.strong_method.diag import final_tables_k2 as FK
from research_integration.strong_method.diag.pilot_ck2_id import CACHE, DINO, KEYS, REPO, RUNS, ST, TAGS, img_key, paths

W, B, PINV = FK.W, FK.B, FK.PINV
feat = lambda L: (L.astype(np.float64) - B) @ PINV.T  # noqa: E731
logit = lambda f: f @ W.T + B                          # noqa: E731
NN, M_PRIMARY = 5, 32


def neighbour_dirs():
    Wn = W / np.linalg.norm(W, axis=1, keepdims=True)
    S = Wn @ Wn.T
    np.fill_diagonal(S, -np.inf)
    nb = np.argsort(-S, axis=1)[:, :NN]
    U = np.concatenate([W[:, None, :] - W[nb]], axis=0).reshape(-1, W.shape[1])
    U = U / np.linalg.norm(U, axis=1, keepdims=True)
    _, sv, Vt = np.linalg.svd(U, full_matrices=False)
    return sv, Vt


def sym_pow(C, p, ridge=True):
    m = C.shape[0]
    if ridge:
        C = C + 1e-6 * np.trace(C) / m * np.eye(m)
    w, V = np.linalg.eigh(C)
    w = np.clip(w, 1e-12, None)
    return (V * w ** p) @ V.T


def recolor(f, U, pop, mu_t_full, C_t_full, diag=False):
    """Map the U-component of all rows of f so that the population rows `pop` get the target mean / covariance."""
    z = f @ U
    zp = z[pop]
    mu_c, C_c = zp.mean(0), np.cov(zp, rowvar=False)
    mu_t, C_t = mu_t_full @ U, U.T @ C_t_full @ U
    if diag:
        A = np.diag(np.sqrt(np.diag(C_t)) / np.sqrt(np.diag(C_c) + 1e-12))
    else:
        A = sym_pow(C_t, 0.5, ridge=False) @ sym_pow(C_c, -0.5)
    z2 = (z - mu_c) @ A.T + mu_t
    return f + (z2 - z) @ U.T


def main():
    cz = np.load(CACHE)
    cidx = {k: i for i, k in enumerate(cz["keys"])}
    Fclean = feat(cz["logits"])
    clean_pred = cz["logits"].argmax(1)
    mu_t, C_t = Fclean.mean(0), np.cov(Fclean, rowvar=False)
    sv, Vt = neighbour_dirs()
    S = {m: Vt[:m].T for m in (16, 32, 64)}
    Wc = W - W.mean(0)
    WPC = np.linalg.svd(Wc, full_matrices=False)[2][:32].T
    RND = [np.linalg.qr(np.random.default_rng(s).normal(size=(W.shape[1], 32)))[0] for s in range(5)]
    FULL = np.eye(W.shape[1])
    e = sv ** 2 / (sv ** 2).sum()
    q0 = {m: float(e[:m].sum()) for m in (16, 32, 64, 128)}
    ang = np.linalg.svd(S[32].T @ WPC, compute_uv=False)

    ARMS = ["base", "O-DSA32", "O-DSA16", "O-DSA64", "O-DIAG32", "O-RND32", "O-WPC32", "O-FULL", "MIX-DSA32"]
    res = {c: {a: {} for a in ARMS} for c in ("TK", "T")}
    q1 = {k: {"share": [], "ratio_in": [], "ratio_out": [], "loss": []} for k in KEYS}
    P32 = S[32] @ S[32].T
    for st in ST:
        for sd in (1, 2, 3):
            kL, kA = FK.K2(), FK.K2()
            zA_, zD_ = RunningZ(), RunningZ()
            for k in KEYS:
                r = lambda arm: np.load(RUNS / TAGS[sd] / st / arm / k / "outputs.npz")  # noqa: E731
                zL, zA = r("PO_LR"), r("PO_LR_ALL")
                y = zL["labels"]; assert np.array_equal(zA["labels"], y)
                kn = y >= 0
                Ld = np.load(DINO / st / f"{k}.npz")["logits"]
                GL, GA = kL(zL["logits"]), kA(zA["logits"])
                fG = feat(GL)
                lpd = logsm(Ld)
                auc = float(roc_auc_score(kn, zA_(lse(GA)) + zD_(lse(Ld))))
                if sd == 1:
                    pth = paths(st, k)
                    ci = np.array([cidx[img_key(p)] for p in pth[kn]])
                    d = fG[kn] - Fclean[ci]
                    q1[k]["share"].append(float(((d @ P32) ** 2).sum() / (d ** 2).sum()))
                    fk, fc = fG[kn], Fclean[ci]
                    tin = np.trace(np.cov(fk @ S[32], rowvar=False)) / np.trace(np.cov(fc @ S[32], rowvar=False))
                    Po = np.eye(W.shape[1]) - P32
                    tout = np.trace(np.cov(fk @ Po, rowvar=False)) / np.trace(np.cov(fc @ Po, rowvar=False))
                    q1[k]["ratio_in"].append(float(tin)); q1[k]["ratio_out"].append(float(tout))
                    clean_acc = float((clean_pred[ci] == y[kn]).mean())
                    tk_acc = float((GL.argmax(1)[kn] == y[kn]).mean())
                    q1[k]["loss"].append(100 * (clean_acc - tk_acc))
                allp = np.ones(len(y), bool)
                for a in ARMS:
                    if a == "base":
                        f2 = fG
                    elif a == "O-RND32":
                        f2 = None
                    else:
                        U, pop, dg = {"O-DSA32": (S[32], kn, False), "O-DSA16": (S[16], kn, False),
                                      "O-DSA64": (S[64], kn, False), "O-DIAG32": (S[32], kn, True),
                                      "O-WPC32": (WPC, kn, False), "O-FULL": (FULL, kn, False),
                                      "MIX-DSA32": (S[32], allp, False)}[a]
                        f2 = recolor(fG, U, pop, mu_t, C_t, dg)
                    accs = {"TK": [], "T": []}
                    for f_ in ([recolor(fG, R, kn, mu_t, C_t) for R in RND] if a == "O-RND32" else [f2]):
                        L2 = logit(f_)
                        accs["TK"].append(float((L2.argmax(1)[kn] == y[kn]).mean()))
                        accs["T"].append(float((((logsm(L2) + lpd) / 2).argmax(1)[kn] == y[kn]).mean()))
                    for cfg in ("TK", "T"):
                        acc = float(np.mean(accs[cfg]))
                        res[cfg][a].setdefault((st, k), []).append((100 * acc, 100 * auc, 100 * hm(acc, auc)))
            print(f"{st} s{sd} done", file=sys.stderr, flush=True)

    P = print
    P("# DSA stage 0 (PILOT_DSA0.md), RTX 3060 IN-C stored logits, seeds 1-3, r 0.50 (identification only)\n")
    P("## Q0. Spectrum of neighbour directions (5 NN per class, 5000 unit vectors)\n")
    P("| top m | 16 | 32 | 64 | 128 |"); P("|---|---|---|---|---|")
    P(f"| energy share | {q0[16]:.3f} | {q0[32]:.3f} | {q0[64]:.3f} | {q0[128]:.3f} |")
    P(f"\nDimension share of m = 32: {32 / W.shape[1]:.3f}. Cosines of principal angles S32 vs WPC32: "
      f"max {ang.max():.3f}, mean {ang.mean():.3f}.\n")
    P("## Q1. Damage location (seed 1, knowns, PO_LR after K2 vs clean source feature of the same image)\n")
    P("| Corruption | share of ||d||^2 in S32 | var ratio in S32 | var ratio outside | ACC loss vs clean (pp) |")
    P("|---|---|---|---|---|")
    rin, rlo = [], []
    for k in KEYS:
        q = q1[k]
        ri, ro = np.mean(q["ratio_in"]), np.mean(q["ratio_out"])
        rin.append(ri / ro); rlo.append(np.mean(q["loss"]))
        P(f"| {k} | {np.mean(q['share']):.3f} | {ri:.3f} | {ro:.3f} | {np.mean(q['loss']):.2f} |")
    rho, pv = spearmanr(rin, rlo)
    P(f"\nSpearman (ratio in S / ratio outside) vs ACC loss over 15 corruptions: rho {rho:+.3f} (p {pv:.3f}).\n")
    P("## Q2. Oracle ceiling (unit = stream x domain, seed mean, 90 units)\n")
    agg = {}
    out = {"q0": q0, "q1_spearman": [float(rho), float(pv)]}
    for cfg in ("TK", "T"):
        P(f"### {cfg} ({'ViT class branch only' if cfg == 'TK' else 'TRIADE class (V + DINOv2)'})\n")
        P("| Arm | ACC | dACC vs base | wins | Wilcoxon p | dH (T AUROC) |"); P("|---|---|---|---|---|---|")
        for a in ARMS:
            u = np.array([np.mean(v, 0) for _, v in sorted(res[cfg][a].items())]); agg[(cfg, a)] = u
        for a in ARMS:
            u = agg[(cfg, a)]; dd = u - agg[(cfg, "base")]
            p = wilcoxon(dd[:, 0])[1] if np.any(dd[:, 0] != 0) else 1.0
            P(f"| {a} | {u[:, 0].mean():.2f} | {dd[:, 0].mean():+.2f} | {int((dd[:, 0] > 0).sum())}/90 | {p:.1e} | "
              f"{dd[:, 2].mean():+.2f} |")
            out[f"{cfg}/{a}"] = {"acc": float(u[:, 0].mean()), "dacc": float(dd[:, 0].mean()),
                                 "wins": int((dd[:, 0] > 0).sum()), "dh": float(dd[:, 2].mean())}
        P("")
    d = lambda a: agg[("T", a)][:, 0] - agg[("T", "base")][:, 0]  # noqa: E731
    da, dr, dm = d("O-DSA32"), d("O-RND32"), d("MIX-DSA32")
    ok_a = da.mean() >= 0.50 and (da > 0).sum() >= 60
    ok_b = da.mean() - dr.mean() >= 0.30
    ok_c = dm.mean() >= 0.00
    verdict = "GO" if (ok_a and ok_b and ok_c) else ("NO-GO (oracle-only)" if ok_a and ok_b else "NO-GO")
    P("## Verdict (T)\n")
    P(f"- (a) dACC O-DSA32 {da.mean():+.2f} ({(da > 0).sum()}/90): {'pass' if ok_a else 'fail'} (>= +0.50, >= 60/90)")
    P(f"- (b) O-DSA32 - O-RND32 {da.mean() - dr.mean():+.2f}: {'pass' if ok_b else 'fail'} (>= +0.30)")
    P(f"- (c) dACC MIX-DSA32 {dm.mean():+.2f}: {'pass' if ok_c else 'fail'} (>= 0.00)")
    P(f"\n**{verdict}**")
    out["verdict"] = verdict
    (REPO / "research_integration/strong_method/logs/pilot_dsa0.json").write_text(
        json.dumps(out, indent=1), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
