"""UDIR (PILOT_UDIR.md, frozen). CPU only, RTX 3060 IN-C stored logits, A3 protocol.
  <doco python> -B -m research_integration.strong_method.diag.udir part <stream>     # one stream per process
  <doco python> -B -m research_integration.strong_method.diag.udir merge > logs/udir.md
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
PD = LOG / "udir_parts"
CAL = ["K-all", "O-UN32", "D32", "D16", "V32", "R32"]
ARMS = ["none"] + CAL


class MuSel:
    """mu from a selected subset, sd from the whole batch; EMA 0.9 each (K2 path when the subset is the whole batch)."""

    def __init__(self):
        self.mu = self.sd = None
        self.prec = []

    def __call__(self, f, sel, unk):
        out = np.empty_like(f)
        for bi, i in enumerate(range(0, len(f), 64)):
            x = f[i:i + 64]; s = sel[bi]
            mu = x[s].mean(0); sd = x.std(0) + 1e-6
            self.prec.append(float(unk[i:i + 64][s].mean()))
            self.mu = mu if self.mu is None else 0.9 * self.mu + 0.1 * mu
            self.sd = sd if self.sd is None else 0.9 * self.sd + 0.1 * sd
            out[i:i + 64] = (x - self.mu) / self.sd * SD_SRC + MU_SRC
        return out @ W.T + B


def top(v, n):
    m = np.zeros(len(v), bool); m[np.argsort(-v, kind="stable")[:min(n, len(v))]] = True
    return m


def selections(unk, uD, uV, rng):
    S = {a: [] for a in CAL}
    for i in range(0, len(unk), 64):
        u = unk[i:i + 64]; n = len(u)
        S["K-all"].append(np.ones(n, bool))
        g = np.flatnonzero(u); m = np.zeros(n, bool)
        if len(g) < 2:
            m[:] = True
        else:
            m[rng.choice(g, min(32, len(g)), replace=False)] = True
        S["O-UN32"].append(m)
        S["D32"].append(top(uD[i:i + 64], 32)); S["D16"].append(top(uD[i:i + 64], 16))
        S["V32"].append(top(uV[i:i + 64], 32))
        m = np.zeros(n, bool); m[rng.choice(n, min(32, n), replace=False)] = True
        S["R32"].append(m)
    return S


def part(st):
    res, prec = {}, {}
    for sd in (1, 2, 3):
        for r in A3_R:
            cal = {a: MuSel() for a in CAL}
            zz = {a: (RunningZ(), RunningZ()) for a in ARMS}
            rng_r = np.random.default_rng(0)
            for k in KEYS:
                L, used, y, Ld = load(st, sd, k)
                if r != 0.50:
                    ix = sub_index(y, r, rng_r); L, y, Ld = L[ix], y[ix], Ld[ix]
                unk = y < 0; f = (L.astype(np.float64) - B) @ PINV.T
                lpd, ed = logsm(Ld), lse(Ld)
                rng = np.random.default_rng([ST.index(st), sd, int(r * 100), KEYS.index(k)])
                S = selections(unk, -ed, -lse(L.astype(np.float64)), rng)
                Lc = {a: cal[a](f, S[a], unk) for a in CAL}
                Lc["none"] = L.astype(np.float64)
                for a in ARMS:
                    lc, ec = logsm(Lc[a]), lse(Lc[a])
                    rows = {"FK": metrics(lc, ec, y), "PACE": metrics((lc + lpd) / 2, zz[a][0](ec) + zz[a][1](ed), y)}
                    for cfg, m in rows.items():
                        res.setdefault((r, cfg, a), {}).setdefault((st, k), []).append(m)
            for a, c in cal.items():
                prec.setdefault((r, a), []).extend(c.prec)
        print(f"{st} s{sd} done", file=sys.stderr, flush=True)
    PD.mkdir(exist_ok=True)
    pickle.dump((res, prec), open(PD / f"{st}.pkl", "wb"))


def merge():
    res, prec = {}, {}
    for st in ST:
        r_, p_ = pickle.load(open(PD / f"{st}.pkl", "rb"))
        for key, v in r_.items():
            res.setdefault(key, {}).update(v)
        for key, v in p_.items():
            prec.setdefault(key, []).extend(v)
    P = print; ref = json.load(open(OUTJ))
    P("# UDIR: label-free unknown-mean recentring (PILOT_UDIR.md), RTX 3060 IN-C sev 5, seeds 1-3, A3 protocol\n")
    P("Unit = (stream, domain), seed mean, 90 units. mu from the subset, sd from the whole batch, EMA 0.9. "
      "O-UN32 uses labels (ceiling). D = DINOv2 energy, V = raw ViT energy, R = random.\n")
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
    U = {key: units(v) for key, v in res.items()}
    out = {"r": A3_R, "arms": ARMS}
    for cfg in ("PACE", "FK"):
        P(f"## {cfg} ({'F+K2+DINOv2' if cfg == 'PACE' else 'F+K2, no DINOv2'})\n")
        P("| r | arm | ACC | AUROC | H | dH vs K-all | wins | p | dAUROC | dACC | unknown share of S |")
        P("|---|---|---|---|---|---|---|---|---|---|---|")
        for r in A3_R:
            b = U[(r, cfg, "K-all")]
            for a in ARMS:
                u = U[(r, cfg, a)]; m = u.mean(0); d = u[:, 2] - b[:, 2]
                p = wilcoxon(d)[1] if np.any(d != 0) else 1.0
                pr = f"{np.mean(prec[(r, a)]):.2f}" if a != "none" else "--"
                P(f"| {r:.2f} | {a} | {m[0]:.2f} | {m[1]:.2f} | {m[2]:.2f} | {d.mean():+.2f} | {(d > 0).sum()}/90 | "
                  f"{p:.1e} | {(u[:, 1] - b[:, 1]).mean():+.2f} | {(u[:, 0] - b[:, 0]).mean():+.2f} | {pr} |")
                out[f"{cfg}/{r}/{a}"] = {"m": m[:3].tolist(), "dH": float(d.mean()), "wins": int((d > 0).sum()),
                                         "dAUROC": float((u[:, 1] - b[:, 1]).mean()),
                                         "dACC": float((u[:, 0] - b[:, 0]).mean()),
                                         "prec": float(np.mean(prec[(r, a)])) if a != "none" else None}
            P("|  |  |  |  |  |  |  |  |  |  |  |")
        P("")
    g = {r: out[f"PACE/{r}/D32"] for r in A3_R}
    dr = U[(0.5, "PACE", "D32")][:, 2] - U[(0.5, "PACE", "R32")][:, 2]
    ok_a = g[0.5]["dH"] >= 0.30 and g[0.5]["wins"] >= 60
    ok_b = g[0.10]["dH"] >= -0.10
    ok_c = dr.mean() > 0 and (dr > 0).sum() >= 60
    P("## Decision (PACE, primary arm D32)\n")
    P(f"(a) r 0.50 D32 - K-all {g[0.5]['dH']:+.2f} ({g[0.5]['wins']}/90) -> {'pass' if ok_a else 'fail'}")
    P(f"(b) r 0.10 D32 - K-all {g[0.10]['dH']:+.2f} -> {'pass' if ok_b else 'fail'}")
    P(f"(c) r 0.50 D32 - R32 {dr.mean():+.2f} ({(dr > 0).sum()}/90) -> {'pass' if ok_c else 'fail'}\n")
    P(f"**UDIR {'GO' if ok_a and ok_b and ok_c else 'NO-GO'}**")
    out["go"] = bool(ok_a and ok_b and ok_c)
    with open(LOG / "udir.json", "w", newline="\n") as fh:
        json.dump(out, fh, indent=1)


if __name__ == "__main__":
    {"part": lambda: part(sys.argv[2]), "merge": merge}[sys.argv[1]]()
