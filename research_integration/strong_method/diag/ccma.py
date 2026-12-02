"""CCMA (PILOT_CCMA.md, frozen). Stage 0 = oracle ceiling. CPU only, RTX 3060 IN-C stored logits, A3 protocol.
  <doco python> -B -m research_integration.strong_method.diag.ccma stage0 > research_integration/strong_method/logs/ccma_stage0.md
"""
from __future__ import annotations

import json
import sys

import numpy as np
from scipy.stats import wilcoxon

from research_integration.dual_backbone.final_system import RunningZ, logsm, lse
from research_integration.strong_method.diag.pilot_pace_abl import (A3_R, B, KEYS, MU_SRC, OUTJ, PINV, REPO, SD_SRC, ST,
                                                                     W, load, metrics, sub_index, units)

LOG = REPO / "research_integration/strong_method/logs"
QS, KAPPAS = [0.50, 0.75, 1.00], [0, 32]


class CCMA:
    """K2 with weighted batch moments. q=None -> uniform weights (= K2, bit-identical path)."""

    def __init__(self, q=None, kappa=0, wmax=None):
        self.q, self.kappa, self.wmax = q, kappa, wmax
        self.mu = self.sd = None
        self.share, self.neff, self.fallback, self.nb = [], [], 0, 0

    def __call__(self, f, p, unk):
        out = np.empty_like(f)
        for i in range(0, len(f), 64):
            x, pb, u = f[i:i + 64], p[i:i + 64], unk[i:i + 64]
            pbar = float(pb.mean()); self.nb += 1
            if self.q is None or pbar <= 0 or pbar >= 1:
                self.fallback += self.q is not None
                mu, sd = x.mean(0), x.std(0) + 1e-6
                w = np.ones(len(x))
            else:
                w = self.q / pbar * pb + (1 - self.q) / (1 - pbar) * (1 - pb)
                if self.wmax is not None:
                    w = np.minimum(w, self.wmax)
                sw = w.sum(); mu = w @ x / sw; var = w @ (x - mu) ** 2 / sw
                ne = sw ** 2 / (w ** 2).sum()
                if self.kappa:
                    var = (ne * var + self.kappa * SD_SRC ** 2) / (ne + self.kappa)
                sd = np.sqrt(var) + 1e-6
            self.share.append(float(w[u].sum() / w.sum())); self.neff.append(float(w.sum() ** 2 / (w ** 2).sum()))
            self.mu = mu if self.mu is None else 0.9 * self.mu + 0.1 * mu
            self.sd = sd if self.sd is None else 0.9 * self.sd + 0.1 * sd
            out[i:i + 64] = (x - self.mu) / self.sd * SD_SRC + MU_SRC
        return out @ W.T + B


ORC = [f"orc-q{int(q * 100)}-k{k}" for q in QS for k in KAPPAS]
ARMS = ["none", "K-all"] + [f"{a}-{u}" for a in ORC for u in ("joint", "det")]


def stage0():
    res, diag = {}, {}
    for st in ST:
        for sd in (1, 2, 3):
            for r in A3_R:
                cal = {"K-all": CCMA()}
                for q in QS:
                    for k in KAPPAS:
                        cal[f"orc-q{int(q * 100)}-k{k}"] = CCMA(q, k)
                zz = {a: (RunningZ(), RunningZ()) for a in ARMS}
                rng_r = np.random.default_rng(0)
                for k in KEYS:
                    L, used, y, Ld = load(st, sd, k)
                    if r != 0.50:
                        ix = sub_index(y, r, rng_r); L, y, Ld = L[ix], y[ix], Ld[ix]
                    unk = y < 0; f = (L.astype(np.float64) - B) @ PINV.T; p = unk.astype(np.float64)
                    lpd, ed = logsm(Ld), lse(Ld)
                    Lc = {a: c(f, p, unk) for a, c in cal.items()}
                    Lc["none"] = L.astype(np.float64)
                    for a in ARMS:
                        if a in ("none", "K-all"):
                            Lcls = Lsc = Lc[a]
                        else:
                            base, use = a.rsplit("-", 1)
                            Lsc = Lc[base]; Lcls = Lsc if use == "joint" else Lc["K-all"]
                        lc, ec = logsm(Lcls), lse(Lsc)
                        rows = {"FK": metrics(lc, ec, y),
                                "PACE": metrics((lc + lpd) / 2, zz[a][0](ec) + zz[a][1](ed), y)}
                        for cfg, m in rows.items():
                            res.setdefault((r, cfg, a), {}).setdefault((st, k), []).append(m)
                for a, c in cal.items():
                    d = diag.setdefault((r, a), [[], [], 0, 0])
                    d[0] += c.share; d[1] += c.neff; d[2] += c.fallback; d[3] += c.nb
            print(f"{st} s{sd} done", file=sys.stderr, flush=True)
    return res, diag


def report0(res, diag):
    P = print
    ref = json.load(open(OUTJ))
    P("# CCMA stage 0: oracle ceiling (PILOT_CCMA.md), RTX 3060 IN-C sev 5, seeds 1-3, A3 protocol\n")
    P("Unit = (stream, domain), seed mean, 90 units. Oracle arms use true labels for the weights (not a method).\n")
    bad = []
    for r in A3_R:
        for cfg in ("PACE", "FK"):
            for a in ("none", "K-all"):
                key = f"A1/{cfg}/{a}" if r == 0.5 else f"A3/{cfg}/{r}/{a}"
                m = units(res[(r, cfg, a)]).mean(0)
                if np.abs(m[:3] - np.array(ref[key][:3])).max() > 1e-6:
                    bad.append((r, cfg, a, m[:3].round(4).tolist(), ref[key][:3]))
    P(f"## Gate (none / K-all reproduce pilot_pace_abl.json)\n\n**{'PASS' if not bad else 'FAIL'}**"
      f"{'' if not bad else ' ' + str(bad)}\n")
    if bad:
        return
    out = {"r": A3_R, "arms": ARMS}
    U = {key: units(v) for key, v in res.items()}
    for cfg in ("PACE", "FK"):
        P(f"## {cfg} ({'F+K2+DINOv2' if cfg == 'PACE' else 'F+K2, no DINOv2'})\n")
        P("| r | arm | ACC | AUROC | H | dH vs K-all | wins | p | dAUROC | unknown share | n_eff | fallback |")
        P("|---|---|---|---|---|---|---|---|---|---|---|---|")
        for r in A3_R:
            b = U[(r, cfg, "K-all")]
            for a in ARMS:
                u = U[(r, cfg, a)]; m = u.mean(0); d = u[:, 2] - b[:, 2]
                p = wilcoxon(d)[1] if np.any(d != 0) else 1.0
                cal = a if a in ("K-all",) else a.rsplit("-", 1)[0] if a != "none" else None
                if cal:
                    dg = diag[(r, cal)]; sh, ne, fb = np.mean(dg[0]), np.mean(dg[1]), f"{dg[2]}/{dg[3]}"
                    sh, ne = f"{sh:.2f}", f"{ne:.1f}"
                else:
                    sh = ne = fb = "--"
                P(f"| {r:.2f} | {a} | {m[0]:.2f} | {m[1]:.2f} | {m[2]:.2f} | {d.mean():+.2f} | {(d > 0).sum()}/90 | "
                  f"{p:.1e} | {(u[:, 1] - b[:, 1]).mean():+.2f} | {sh} | {ne} | {fb} |")
                out[f"{cfg}/{r}/{a}"] = {"m": m[:3].tolist(), "dH": float(d.mean()), "wins": int((d > 0).sum()),
                                         "dAUROC": float((u[:, 1] - b[:, 1]).mean()), "dACC": float((u[:, 0] - b[:, 0]).mean())}
            P("|  |  |  |  |  |  |  |  |  |  |  |  |")
        P("")
    cand = ARMS[2:]
    best = max(cand, key=lambda a: np.mean([out[f"PACE/{r}/{a}"]["m"][2] for r in A3_R]))
    g = {r: out[f"PACE/{r}/{best}"] for r in A3_R}
    ok_a = g[0.10]["dH"] >= 0.30 and g[0.10]["wins"] >= 60
    ok_b = g[0.50]["dH"] >= 0.30 and g[0.50]["wins"] >= 60
    ok_c = all(v["dH"] >= 0 for v in g.values())
    P(f"## Decision (PACE)\nA* = {best} (in-sample best mean H over the 5 ratios)\n")
    for r in A3_R:
        P(f"- r {r:.2f}: dH vs K-all {g[r]['dH']:+.2f} ({g[r]['wins']}/90)")
    P(f"\n(a) r 0.10 {'pass' if ok_a else 'fail'}; (b) r 0.50 {'pass' if ok_b else 'fail'}; (c) dH >= 0 at every r "
      f"{'pass' if ok_c else 'fail'}\n\n**Stage 0 {'GO' if ok_a and ok_b and ok_c else 'NO-GO'}**")
    out["best"] = best; out["go"] = bool(ok_a and ok_b and ok_c)
    json.dump(out, open(LOG / "ccma_stage0.json", "w"), indent=1)


def gmm_post(fifo, u):
    """2-component 1-D Gaussian mixture by EM on the FIFO (median-split init); posterior of the larger-mean component."""
    x = np.asarray(fifo, np.float64); med = np.median(x)
    lo, hi = x[x <= med], x[x > med]
    if len(lo) < 2 or len(hi) < 2:
        return np.full(len(u), 0.5)
    m = np.array([lo.mean(), hi.mean()]); v = np.array([lo.var(), hi.var()]) + 1e-6; pi = np.array([0.5, 0.5])
    prev = -np.inf
    for _ in range(200):
        lp = -0.5 * ((x[:, None] - m) ** 2 / v + np.log(2 * np.pi * v)) + np.log(pi)
        mx = lp.max(1, keepdims=True); ll = (mx[:, 0] + np.log(np.exp(lp - mx).sum(1))).sum()
        g = np.exp(lp - mx); g /= g.sum(1, keepdims=True)
        n = g.sum(0) + 1e-12; pi = n / n.sum(); m = (g * x[:, None]).sum(0) / n
        v = (g * (x[:, None] - m) ** 2).sum(0) / n + 1e-6
        if ll - prev < 1e-8:
            break
        prev = ll
    lp = -0.5 * ((u[:, None] - m) ** 2 / v + np.log(2 * np.pi * v)) + np.log(pi)
    g = np.exp(lp - lp.max(1, keepdims=True)); g /= g.sum(1, keepdims=True)
    return g[:, int(np.argmax(m))]


class CCMALF(CCMA):
    """Label-free CCMA: p_i from a GMM on u = -lse(V calibrated with the state BEFORE the batch), FIFO 512."""

    def __init__(self, q, kappa, wmax, permute=False, seed=0):
        super().__init__(q, kappa, wmax)
        self.fifo, self.permute = [], permute
        self.rng = np.random.default_rng(seed)
        self.pk, self.pu = [], []

    def __call__(self, f, unk):
        out = np.empty((len(f), W.shape[0]))                         # logits
        for i in range(0, len(f), 64):
            x, u_t = f[i:i + 64], unk[i:i + 64]
            Lb = x if self.mu is None else (x - self.mu) / self.sd * SD_SRC + MU_SRC
            Lb = Lb @ W.T + B
            u = -lse(Lb)
            self.fifo = (self.fifo + u.tolist())[-512:]
            p = gmm_post(self.fifo, u) if len(self.fifo) >= 64 else np.full(len(u), 0.5)
            if self.permute:
                p = self.rng.permutation(p)
            self.pk += p[~u_t].tolist(); self.pu += p[u_t].tolist()
            out[i:i + 64] = super().__call__(x, p, u_t)
        return out


S1 = {"K-all": None, "CCMA-LF": False, "CCMA-LF-perm": True}


def stage1(streams=ST):
    from sklearn.metrics import roc_auc_score
    a0 = json.load(open(LOG / "ccma_stage0.json"))["best"]          # orc-q{Q}-k{K}-{use}
    _, qs, ks, use = a0.split("-"); q, kap = int(qs[1:]) / 100, int(ks[1:])
    res, diag = {}, {}
    for st in streams:
        for sd in (1, 2, 3):
            for r in A3_R:
                cal = {"K-all": CCMA()}
                cal["CCMA-LF"] = CCMALF(q, kap, 5.0)
                cal["CCMA-LF-perm"] = CCMALF(q, kap, 5.0, permute=True, seed=ST.index(st) * 10 + sd)
                zz = {a: (RunningZ(), RunningZ()) for a in S1}
                rng_r = np.random.default_rng(0)
                for k in KEYS:
                    L, used, y, Ld = load(st, sd, k)
                    if r != 0.50:
                        ix = sub_index(y, r, rng_r); L, y, Ld = L[ix], y[ix], Ld[ix]
                    unk = y < 0; f = (L.astype(np.float64) - B) @ PINV.T
                    lpd, ed = logsm(Ld), lse(Ld)
                    Lc = {"K-all": cal["K-all"](f, unk.astype(np.float64), unk)}
                    for a in ("CCMA-LF", "CCMA-LF-perm"):
                        Lc[a] = cal[a](f, unk)
                    for a in S1:
                        Lsc = Lc[a]; Lcls = Lsc if (a == "K-all" or use == "joint") else Lc["K-all"]
                        lc, ec = logsm(Lcls), lse(Lsc)
                        rows = {"FK": metrics(lc, ec, y),
                                "PACE": metrics((lc + lpd) / 2, zz[a][0](ec) + zz[a][1](ed), y)}
                        for cfg, m in rows.items():
                            res.setdefault((r, cfg, a), {}).setdefault((st, k), []).append(m)
                for a, c in cal.items():
                    d = diag.setdefault((r, a), [[], [], 0, 0, []])
                    d[0] += c.share; d[1] += c.neff; d[2] += c.fallback; d[3] += c.nb
                    if a != "K-all" and c.pk and c.pu:
                        d[4].append(roc_auc_score(np.r_[np.zeros(len(c.pk)), np.ones(len(c.pu))], np.r_[c.pk, c.pu]))
            print(f"{st} s{sd} done", file=sys.stderr, flush=True)
    return res, diag, a0


def report1(res, diag, a0):
    P = print
    ref = json.load(open(OUTJ))
    P("# CCMA stage 1: label-free (PILOT_CCMA.md), RTX 3060 IN-C sev 5, seeds 1-3, A3 protocol\n")
    P(f"Settings from stage-0 A* = {a0}; w_max 5; GMM on FIFO 512 of u = -lse(V calibrated with the state before the "
      f"batch). Unit = (stream, domain), seed mean, 90 units.\n")
    bad = []
    for r in A3_R:
        for cfg in ("PACE", "FK"):
            key = f"A1/{cfg}/K-all" if r == 0.5 else f"A3/{cfg}/{r}/K-all"
            m = units(res[(r, cfg, "K-all")]).mean(0)
            if np.abs(m[:3] - np.array(ref[key][:3])).max() > 1e-6:
                bad.append((r, cfg, m[:3].round(4).tolist(), ref[key][:3]))
    P(f"## Gate (K-all reproduces pilot_pace_abl.json)\n\n**{'PASS' if not bad else 'FAIL'}**{'' if not bad else ' ' + str(bad)}\n")
    if bad:
        return
    U = {key: units(v) for key, v in res.items()}
    out = {"r": A3_R, "A*": a0}
    for cfg in ("PACE", "FK"):
        P(f"## {cfg}\n")
        P("| r | arm | ACC | AUROC | H | dH vs K-all | wins | p | dAUROC | unknown share of weights | n_eff | AUROC of p |")
        P("|---|---|---|---|---|---|---|---|---|---|---|---|")
        for r in A3_R:
            b = U[(r, cfg, "K-all")]
            for a in S1:
                u = U[(r, cfg, a)]; m = u.mean(0); d = u[:, 2] - b[:, 2]
                p = wilcoxon(d)[1] if np.any(d != 0) else 1.0
                dg = diag[(r, a)]; pa = f"{100 * np.mean(dg[4]):.1f}" if dg[4] else "--"
                P(f"| {r:.2f} | {a} | {m[0]:.2f} | {m[1]:.2f} | {m[2]:.2f} | {d.mean():+.2f} | {(d > 0).sum()}/90 | "
                  f"{p:.1e} | {(u[:, 1] - b[:, 1]).mean():+.2f} | {np.mean(dg[0]):.2f} | {np.mean(dg[1]):.1f} | {pa} |")
                out[f"{cfg}/{r}/{a}"] = {"m": m[:3].tolist(), "dH": float(d.mean()), "wins": int((d > 0).sum()),
                                         "dAUROC": float((u[:, 1] - b[:, 1]).mean()), "share": float(np.mean(dg[0]))}
        P("")
    g = {r: out[f"PACE/{r}/CCMA-LF"] for r in A3_R}
    dp = U[(0.5, "PACE", "CCMA-LF")][:, 2] - U[(0.5, "PACE", "CCMA-LF-perm")][:, 2]
    ok_a = g[0.5]["dH"] >= 0.30 and g[0.5]["wins"] >= 60
    ok_b = g[0.10]["dH"] >= -0.10
    ok_c = dp.mean() > 0 and (dp > 0).sum() >= 60
    P("## Decision (PACE)\n")
    P(f"(a) r 0.50 CCMA-LF - K-all {g[0.5]['dH']:+.2f} ({g[0.5]['wins']}/90) -> {'pass' if ok_a else 'fail'}")
    P(f"(b) r 0.10 CCMA-LF - K-all {g[0.10]['dH']:+.2f} -> {'pass' if ok_b else 'fail'}")
    P(f"(c) r 0.50 CCMA-LF - permuted {dp.mean():+.2f} ({(dp > 0).sum()}/90) -> {'pass' if ok_c else 'fail'}\n")
    P(f"**Stage 1 {'GO' if ok_a and ok_b and ok_c else 'NO-GO'}**")
    out["go"] = bool(ok_a and ok_b and ok_c)
    with open(LOG / "ccma_stage1.json", "w", newline="\n") as fh:
        json.dump(out, fh, indent=1)


if __name__ == "__main__":
    if sys.argv[1] == "stage0":
        report0(*stage0())
    elif sys.argv[1] == "stage1-part":                              # one stream per process
        import pickle
        PD = LOG / "ccma_s1_parts"; PD.mkdir(exist_ok=True)
        pickle.dump(stage1([sys.argv[2]]), open(PD / f"{sys.argv[2]}.pkl", "wb"))
    elif sys.argv[1] == "stage1-merge":
        import pickle
        res, diag = {}, {}
        for st in ST:
            r_, d_, a0 = pickle.load(open(LOG / "ccma_s1_parts" / f"{st}.pkl", "rb"))
            for key, v in r_.items():
                res.setdefault(key, {}).update(v)
            for key, v in d_.items():
                d = diag.setdefault(key, [[], [], 0, 0, []])
                d[0] += v[0]; d[1] += v[1]; d[2] += v[2]; d[3] += v[3]; d[4] += v[4]
        report1(res, diag, a0)
