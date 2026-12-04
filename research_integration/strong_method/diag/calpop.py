"""CALPOP (PILOT_CALPOP.md, frozen). CPU only, RTX 3060 IN-C stored logits, A3 protocol.
  <doco python> -B -m research_integration.strong_method.diag.calpop part <stream>     # one stream per process
  <doco python> -B -m research_integration.strong_method.diag.calpop merge > logs/calpop.md
"""
from __future__ import annotations

import json
import pickle
import sys

import numpy as np
from scipy.stats import wilcoxon

from research_integration.dual_backbone.final_system import RunningZ, logsm, lse
from research_integration.strong_method.diag.pilot_pace_abl import (A3_R, B, KEYS, MU_SRC, OUTJ, PINV, REPO, SD_SRC, ST,
                                                                     W, load, metrics, sub_index, units)

LOG = REPO / "research_integration/strong_method/logs"
PD = LOG / "calpop_parts"
LAMS = [0.0, 0.25, 0.5, 0.75]
POP = ["K-all", "K-rk", "K-ru", "K-orc", "K-unk"]
BAL = [f"BAL-{l:g}" for l in LAMS]
ARMS = ["none"] + POP + BAL
PRIMARY = "BAL-0.5"
S_MU = float(lse((MU_SRC @ W.T + B)[None])[0])         # ID score of the calibration target


class EMA:
    def __init__(self):
        self.mu = self.sd = None

    def update(self, x):
        mu, sd = x.mean(0), x.std(0) + 1e-6
        self.mu = mu if self.mu is None else 0.9 * self.mu + 0.1 * mu
        self.sd = sd if self.sd is None else 0.9 * self.sd + 0.1 * sd


class Pop:
    """K2 with the moments from one subset of each batch (== pilot_pace_abl.K2M)."""

    def __init__(self):
        self.s = EMA()

    def __call__(self, f, masks):
        out = np.empty_like(f)
        for bi, i in enumerate(range(0, len(f), 64)):
            x = f[i:i + 64]; m = masks[bi]
            if m.sum() >= 2:
                self.s.update(x[m])
            out[i:i + 64] = x if self.s.mu is None else (x - self.s.mu) / self.s.sd * SD_SRC + MU_SRC
        return out @ W.T + B


class Bal:
    """Separate EMA states for routed R and rejected U, mixed with a fixed weight lam (mixture mean / variance)."""

    def __init__(self, lam):
        self.l, self.r, self.u = lam, EMA(), EMA()

    def __call__(self, f, routed):
        out = np.empty_like(f)
        for i in range(0, len(f), 64):
            x = f[i:i + 64]; m = routed[i:i + 64]
            if m.sum() >= 2:
                self.r.update(x[m])
            if (~m).sum() >= 2:
                self.u.update(x[~m])
            if self.r.mu is not None and self.u.mu is not None:
                l = self.l
                mu = l * self.r.mu + (1 - l) * self.u.mu
                sd = np.sqrt(l * self.r.sd ** 2 + (1 - l) * self.u.sd ** 2 + l * (1 - l) * (self.r.mu - self.u.mu) ** 2)
            elif self.r.mu is not None or self.u.mu is not None:
                s = self.r if self.r.mu is not None else self.u
                mu, sd = s.mu, s.sd
            else:
                out[i:i + 64] = x
                continue
            out[i:i + 64] = (x - mu) / sd * SD_SRC + MU_SRC
        return out @ W.T + B


def masks(n, used, unk):
    sl = [slice(i, min(n, i + 64)) for i in range(0, n, 64)]
    return {"K-all": [np.ones(s.stop - s.start, bool) for s in sl], "K-rk": [used[s] for s in sl],
            "K-ru": [~used[s] for s in sl], "K-orc": [~unk[s] for s in sl], "K-unk": [unk[s] for s in sl]}


def probe(L, kn):
    s = lse(L)
    return [s[kn].mean(), s[~kn].mean(), (s[kn] > S_MU).mean(), (s[~kn] > S_MU).mean()]


def part(st):
    res, prb, share = {}, {}, {}
    for sd in (1, 2, 3):
        for r in A3_R:
            cal = {a: Pop() for a in POP} | {a: Bal(l) for a, l in zip(BAL, LAMS)}
            zz = {a: (RunningZ(), RunningZ()) for a in ARMS}
            rng_r = np.random.default_rng(0)
            for k in KEYS:
                L, used, y, Ld = load(st, sd, k)
                if r != 0.50:
                    ix = sub_index(y, r, rng_r); L, used, y, Ld = L[ix], used[ix], y[ix], Ld[ix]
                unk = y < 0; kn = ~unk
                f = (L.astype(np.float64) - B) @ PINV.T
                lpd, ed = logsm(Ld), lse(Ld)
                mk = masks(len(y), used, unk)
                Lc = {a: cal[a](f, mk[a]) for a in POP} | {a: cal[a](f, used) for a in BAL}
                Lc["none"] = L.astype(np.float64)
                for a in ARMS:
                    lc, ec = logsm(Lc[a]), lse(Lc[a])
                    rows = {"FK": metrics(lc, ec, y), "PACE": metrics((lc + lpd) / 2, zz[a][0](ec) + zz[a][1](ed), y)}
                    for cfg, m in rows.items():
                        res.setdefault((r, cfg, a), {}).setdefault((st, k), []).append(m)
                    prb.setdefault((r, a), {}).setdefault((st, k), []).append(probe(Lc[a], kn))
                share.setdefault(r, []).append([unk[used].mean() if used.any() else np.nan,
                                                unk[~used].mean() if (~used).any() else np.nan, used.mean()])
        print(f"{st} s{sd} done", file=sys.stderr, flush=True)
    PD.mkdir(exist_ok=True)
    pickle.dump((res, prb, share), open(PD / f"{st}.pkl", "wb"))


def merge():
    res, prb, share = {}, {}, {}
    for st in ST:
        r_, p_, s_ = pickle.load(open(PD / f"{st}.pkl", "rb"))
        for key, v in r_.items():
            res.setdefault(key, {}).update(v)
        for key, v in p_.items():
            prb.setdefault(key, {}).update(v)
        for key, v in s_.items():
            share.setdefault(key, []).extend(v)
    P = print; ref = json.load(open(OUTJ))
    P("# CALPOP: calibration-population replay (PILOT_CALPOP.md), RTX 3060 IN-C sev 5, seeds 1-3, A3 protocol\n")
    P("Unit = (stream, domain), seed mean, 90 units. K-rk / K-ru = routed / rejected (label-free); K-orc / K-unk = all "
      "true knowns / unknowns (ORACLE); BAL-l = separate R and U EMA states mixed with fixed weight l on R.\n")
    bad = []
    for r in A3_R:
        for cfg in ("PACE", "FK"):
            for a in ("none", "K-all") + (("K-rk", "K-ru", "K-orc") if r == 0.5 else ()):
                key = f"A1/{cfg}/{a}" if r == 0.5 else f"A3/{cfg}/{r}/{a}"
                m = units(res[(r, cfg, a)]).mean(0)
                if np.abs(m[:3] - np.array(ref[key][:3])).max() > 1e-6:
                    bad.append((r, cfg, a, m[:3].round(4).tolist(), ref[key][:3]))
    P(f"## Gate (none / K-all at every r, K-rk / K-ru / K-orc at r 0.50 reproduce pilot_pace_abl.json)\n\n"
      f"**{'PASS' if not bad else 'FAIL'}**{'' if not bad else ' ' + str(bad)}\n")
    if bad:
        return
    U = {key: units(v) for key, v in res.items()}
    out = {"r": A3_R, "arms": ARMS, "s_mu_src": S_MU}
    P("## Routing composition (unknown share)\n")
    P("| r | routed frac | unknown share of R | unknown share of U |"); P("|---|---|---|---|")
    for r in A3_R:
        s = np.nanmean(np.array(share[r]), 0)
        P(f"| {r:.2f} | {s[2]:.3f} | {s[0]:.3f} | {s[1]:.3f} |")
        out[f"share/{r}"] = s.tolist()
    P("")
    for cfg in ("PACE", "FK"):
        P(f"## {cfg} ({'F+K2+DINOv2' if cfg == 'PACE' else 'F+K2, no DINOv2'})\n")
        P("| r | arm | ACC | AUROC | H | dH vs K-all | wins | p | dAUROC | dACC |"); P("|---|---|---|---|---|---|---|---|---|---|")
        for r in A3_R:
            b = U[(r, cfg, "K-all")]
            for a in ARMS:
                u = U[(r, cfg, a)]; m = u.mean(0); d = u[:, 2] - b[:, 2]
                p = wilcoxon(d)[1] if np.any(d != 0) else 1.0
                P(f"| {r:.2f} | {a} | {m[0]:.2f} | {m[1]:.2f} | {m[2]:.2f} | {d.mean():+.2f} | {(d > 0).sum()}/90 | "
                  f"{p:.1e} | {(u[:, 1] - b[:, 1]).mean():+.2f} | {(u[:, 0] - b[:, 0]).mean():+.2f} |")
                out[f"{cfg}/{r}/{a}"] = {"m": m[:3].tolist(), "dH": float(d.mean()), "wins": int((d > 0).sum()),
                                         "dAUROC": float((u[:, 1] - b[:, 1]).mean()),
                                         "dACC": float((u[:, 0] - b[:, 0]).mean())}
            P("|  |  |  |  |  |  |  |  |  |  |")
        P("")
    P(f"## Probe: ID score s = lse(F logits) vs s(mu_src) = {S_MU:.3f} (FK logits)\n")
    P("| r | arm | mean s known | mean s unknown | known with s > s(mu_src) | unknown with s > s(mu_src) |")
    P("|---|---|---|---|---|---|")
    for r in A3_R:
        for a in ARMS:
            e = units(prb[(r, a)]).mean(0)
            P(f"| {r:.2f} | {a} | {e[0]:.3f} | {e[1]:.3f} | {e[2]:.3f} | {e[3]:.3f} |")
            out[f"probe/{r}/{a}"] = e.tolist()
        P("|  |  |  |  |  |  |")
    P("")
    g = {r: out[f"PACE/{r}/{PRIMARY}"] for r in A3_R}
    ok_a = g[0.10]["dH"] >= 0.30 and g[0.10]["wins"] >= 60
    ok_b = g[0.5]["dH"] >= -0.10
    ok_c = g[0.90]["dH"] >= -0.10
    P(f"## Decision (PACE, primary arm {PRIMARY})\n")
    P(f"(a) r 0.10 {PRIMARY} - K-all {g[0.10]['dH']:+.2f} ({g[0.10]['wins']}/90) -> {'pass' if ok_a else 'fail'}")
    P(f"(b) r 0.50 {PRIMARY} - K-all {g[0.5]['dH']:+.2f} -> {'pass' if ok_b else 'fail'}")
    P(f"(c) r 0.90 {PRIMARY} - K-all {g[0.90]['dH']:+.2f} -> {'pass' if ok_c else 'fail'}\n")
    P(f"**CALPOP {'GO' if ok_a and ok_b and ok_c else 'NO-GO'}**")
    out["go"] = bool(ok_a and ok_b and ok_c)
    with open(LOG / "calpop.json", "w", newline="\n") as fh:
        json.dump(out, fh, indent=1)


if __name__ == "__main__":
    {"part": lambda: part(sys.argv[2]), "merge": merge}[sys.argv[1]]()
