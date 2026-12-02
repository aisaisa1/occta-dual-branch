"""K2 oracle mechanism (PILOT_K2_MECH.md, frozen). CPU only, RTX 3060 IN-C stored logits, ratio 0.50.
  <doco python> -B -m research_integration.strong_method.diag.k2_mech part <stream>     # one stream per process
  <doco python> -B -m research_integration.strong_method.diag.k2_mech merge > logs/k2_mech.md
"""
from __future__ import annotations

import json
import pickle
import sys

import numpy as np
from scipy.stats import wilcoxon

from research_integration.dual_backbone.final_system import RunningZ, logsm, lse
from research_integration.strong_method.diag.pilot_pace_abl import (B, KEYS, MU_SRC, OUTJ, PINV, REPO, SD_SRC, ST, W,
                                                                     load, metrics, units)

LOG = REPO / "research_integration/strong_method/logs"
PD = LOG / "k2_mech_parts"
POPS, PARTS = ["KN", "RND", "UN"], ["both", "mu", "sd"]
ARMS = ["none", "K-all"] + [f"{x}-{m}" for x in POPS for m in PARTS]


class Split:
    """K2 with mu and sd taken from (possibly different) subsets of each batch; EMA 0.9 each; whole batch transformed."""

    def __init__(self, mu_src, sd_src):
        self.ms, self.ss = mu_src, sd_src
        self.mu = self.sd = None
        self.log = {"sdr": [], "dmu": []}

    def __call__(self, f, masks):
        out = np.empty_like(f)
        for bi, i in enumerate(range(0, len(f), 64)):
            x = f[i:i + 64]; mm = masks[bi]
            a = mm[self.ms]; b = mm[self.ss]
            mu = x[a].mean(0); sd = x[b].std(0) + 1e-6
            self.mu = mu if self.mu is None else 0.9 * self.mu + 0.1 * mu
            self.sd = sd if self.sd is None else 0.9 * self.sd + 0.1 * sd
            out[i:i + 64] = (x - self.mu) / self.sd * SD_SRC + MU_SRC
            self.log["sdr"].append(float(np.median(self.sd / SD_SRC)))
            self.log["dmu"].append(float(np.linalg.norm(self.mu - x.mean(0)) / np.linalg.norm(SD_SRC)))
        return out


def masks_for(y, rng):
    out = []
    for i in range(0, len(y), 64):
        yy = y[i:i + 64]; n = len(yy); kn = yy >= 0
        m = {"ALL": np.ones(n, bool)}
        for name, grp in (("KN", np.flatnonzero(kn)), ("UN", np.flatnonzero(~kn)), ("RND", np.arange(n))):
            mk = np.zeros(n, bool)
            if len(grp) < 2:
                mk[:] = True
            else:
                mk[rng.choice(grp, min(32, len(grp)), replace=False)] = True
            m[name] = mk
        out.append(m)
    return out


def energy_stats(L, y):
    e = lse(L); kn = y >= 0; a, b = e[kn], e[~kn]
    return [a.mean(), a.std(), b.mean(), b.std(), a.mean() - b.mean(),
            (a.mean() - b.mean()) / np.sqrt(0.5 * (a.var() + b.var()))]


def part(st):
    res, en, mom = {}, {}, {}
    for sd in (1, 2, 3):
        cal = {"K-all": Split("ALL", "ALL")}
        for x in POPS:
            cal[f"{x}-both"] = Split(x, x); cal[f"{x}-mu"] = Split(x, "ALL"); cal[f"{x}-sd"] = Split("ALL", x)
        zz = {a: (RunningZ(), RunningZ()) for a in ARMS}
        for k in KEYS:
            L, used, y, Ld = load(st, sd, k)
            rng = np.random.default_rng([ST.index(st), sd, KEYS.index(k)])
            mk = masks_for(y, rng)
            f = (L.astype(np.float64) - B) @ PINV.T
            lpd, ed = logsm(Ld), lse(Ld)
            for a in ARMS:
                if a == "none":
                    Lc = L.astype(np.float64); fc = f
                else:
                    fc = cal[a](f, mk); Lc = fc @ W.T + B
                lc, ec = logsm(Lc), lse(Lc)
                rows = {"FK": metrics(lc, ec, y), "PACE": metrics((lc + lpd) / 2, zz[a][0](ec) + zz[a][1](ed), y)}
                for cfg, m in rows.items():
                    res.setdefault((cfg, a), {}).setdefault((st, k), []).append(m)
                nr = np.linalg.norm(fc, axis=1); kn = y >= 0
                en.setdefault(a, {}).setdefault((st, k), []).append(energy_stats(Lc, y) + [nr[kn].mean(), nr[~kn].mean()])
        for a, c in cal.items():
            g = mom.setdefault(a, {"sdr": [], "dmu": []}); g["sdr"] += c.log["sdr"]; g["dmu"] += c.log["dmu"]
        print(f"{st} s{sd} done", file=sys.stderr, flush=True)
    PD.mkdir(exist_ok=True)
    pickle.dump((res, en, mom), open(PD / f"{st}.pkl", "wb"))


def merge():
    res, en, mom = {}, {}, {}
    for st in ST:
        r_, e_, m_ = pickle.load(open(PD / f"{st}.pkl", "rb"))
        for key, v in r_.items():
            res.setdefault(key, {}).update(v)
        for key, v in e_.items():
            en.setdefault(key, {}).update(v)
        for key, v in m_.items():
            g = mom.setdefault(key, {"sdr": [], "dmu": []}); g["sdr"] += v["sdr"]; g["dmu"] += v["dmu"]
    P = print; ref = json.load(open(OUTJ)); out = {}
    P("# K2 oracle mechanism (PILOT_K2_MECH.md), RTX 3060 IN-C sev 5, seeds 1-3, ratio 0.50\n")
    P("Unit = (stream, domain), seed mean, 90 units. KN / UN = true known / unknown (oracle), RND = label-blind random;"
      " N = 32 per batch. -mu: mean from X, sd from whole batch; -sd: mean from whole batch, sd from X.\n")
    bad = [(c, a) for c in ("FK", "PACE") for a in ("none", "K-all")
           if np.abs(units(res[(c, a)]).mean(0)[:3] - np.array(ref[f"A1/{c}/{a}"][:3])).max() > 1e-6]
    P(f"## Gate\n\n**{'PASS' if not bad else 'FAIL ' + str(bad)}**\n")
    if bad:
        return
    for cfg in ("FK", "PACE"):
        P(f"## {cfg} ({'F+K2, ViT only' if cfg == 'FK' else 'F+K2+DINOv2'})\n")
        P("| arm | ACC | AUROC | H | dH vs K-all | wins | p |"); P("|---|---|---|---|---|---|---|")
        b = units(res[(cfg, "K-all")])
        for a in ARMS:
            u = units(res[(cfg, a)]); d = u[:, 2] - b[:, 2]; p = wilcoxon(d)[1] if np.any(d != 0) else 1.0
            m = u.mean(0)
            P(f"| {a} | {m[0]:.2f} | {m[1]:.2f} | {m[2]:.2f} | {d.mean():+.2f} | {(d > 0).sum()}/90 | {p:.1e} |")
            out[f"{cfg}/{a}"] = {"m": m[:3].tolist(), "dH": float(d.mean()), "dAUROC": float((u[:, 1] - b[:, 1]).mean())}
        P("")
    P("## Energy and moments (F logits after calibration, FK)\n")
    P("| arm | lse known | sd | lse unknown | sd | gap | d' | ||f|| known | ||f|| unknown | median sd/sd_src | "
      "||mu - mu_ALL|| / ||sd_src|| |")
    P("|---|---|---|---|---|---|---|---|---|---|---|")
    for a in ARMS:
        e = units(en[a]).mean(0)
        sr = f"{np.mean(mom[a]['sdr']):.3f}" if a in mom else "--"
        dm = f"{np.mean(mom[a]['dmu']):.3f}" if a in mom else "--"
        P(f"| {a} | {e[0]:.3f} | {e[1]:.3f} | {e[2]:.3f} | {e[3]:.3f} | {e[4]:.3f} | {e[5]:.3f} | {e[6]:.2f} | "
          f"{e[7]:.2f} | {sr} | {dm} |")
        out[f"energy/{a}"] = e.tolist()
    P("\n## Reading (pre-stated, FK)\n")
    for x in ("UN", "KN"):
        gb, gm, gs = (out[f"FK/{x}-{m}"]["dH"] for m in PARTS)
        if gb != 0 and gm >= 0.7 * gb and gs <= 0.3 * gb if gb > 0 else gm <= 0.7 * gb and gs >= 0.3 * gb:
            v = "mean carries it"
        elif gb != 0 and (gs >= 0.7 * gb and gm <= 0.3 * gb if gb > 0 else gs <= 0.7 * gb and gm >= 0.3 * gb):
            v = "scale carries it"
        else:
            v = "both / interaction"
        P(f"- {x}: both {gb:+.2f}, mu only {gm:+.2f}, sd only {gs:+.2f} -> **{v}**")
        out[f"reading/{x}"] = v
    with open(LOG / "k2_mech.json", "w", newline="\n") as fh:
        json.dump(out, fh, indent=1)


if __name__ == "__main__":
    {"part": lambda: part(sys.argv[2]), "merge": merge}[sys.argv[1]]()
