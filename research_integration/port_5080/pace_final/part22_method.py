"""PART 22 v1 (PREREG_PART22.md): from the oracle mechanism of PART 21 to a label-free reference estimator. CPU replay of stored
logits only (PO_LR = F, PART 10 plug-in dumps, DINOv2-L logits for T1). Nothing here changes PACE, TRIADE, DOCO, PART 20 or PART 21.

Estimators (label-free): E-rej (rejected by the DOCO router = ~used), E-lam (separate EMA routed / rejected, mixed with lambda),
E-topq (q % lowest raw energy per batch, router-free); each Single (one K2) or Dual (argmax from K2(P1), energy from K2(estimator)).
P6 / P7 / Delta / delta use labels and are ORACLE arms or diagnostics only.
One process, no pool; per-unit checkpoints under $VRDD_5080_ROOT/PART22/ckpt/<stage>/.
  python -B -m research_integration.port_5080.pace_final.part22_method --selftest
  python -B -m research_integration.port_5080.pace_final.part22_method <g1|n1|m1dev|m1test|s1|h1|t1|summary>
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from research_integration.port_5080.pace_final import part21_theory as P

X, T2, PH = P.X, P.T2, P.PH
W, B, MU, SD, JW, C, EPS, RHO = P.W, P.B, P.MU, P.SD, P.JW, P.C, P.EPS, P.RHO
ROOT = Path(os.environ.get("VRDD_5080_ROOT", "")) / "PART22"
CK = ROOT / "ckpt"
P21CK = Path(os.environ.get("VRDD_5080_ROOT", "")) / "PART21" / "ckpt"
OUT = X.MIR / "22_method"
PREREG = OUT / "PREREG_PART22.md"
NMIN = 8
BN = ("imagenet_c", "laion_c")
DEV = ("imagenet_c", "places365", 1)
REFP = ("P1", "P2", "P6", "P7")
EST = ("rej", "lam0.25", "lam0.5", "top25", "top50")
POPS = REFP + ("rej", "lam0") + EST[1:]
MODES = ("S", "D")
CONFIGS = [f"{p}|{m}" for p in EST for m in MODES]
TOPQ = [c for c in CONFIGS if c.startswith("top")]
NAME = {"rej": "E-rej", "lam0": "E-lam λ0", "lam0.25": "E-lam λ0.25", "lam0.5": "E-lam λ0.5", "top25": "E-topq 25", "top50": "E-topq 50",
        "P1": "P1 all", "P2": "P2 routed-known", "P6": "P6 ORACLE known", "P7": "P7 ORACLE unknown"}
MODE = {"S": "Single", "D": "Dual"}
TEST = [(bn, st, sd) for bn in BN for st in X.CONF[bn] for sd in (1, 2, 3)]
DESC = [("imagenet_c", "places365", 2), ("imagenet_c", "places365", 3)]
I1 = [("laion_c_i1", st, sd) for st in X.ST for sd in (1, 2, 3)]
RATIOS = (0.1, 0.25, 0.5, 0.75, 0.9)


# ---------------------------------------------------------------- reference states
class Ema:
    """K2X moment state of one population. nmin 2 + whole batch on an empty state = part20_k2x.K2X exactly; nmin 8 = PREREG C.2."""

    def __init__(self, nmin):
        self.nmin, self.mu, self.sd, self.skip, self.steps, self.sizes = nmin, None, None, 0, 0, []

    def step(self, x, m):
        self.steps += 1; xp = x if m is None else x[m]; self.sizes.append(len(xp))
        if len(xp) < self.nmin:
            self.skip += 1
            if self.mu is not None:
                return self.mu, self.sd
            xp = x
        mu, sd = xp.mean(0), xp.std(0) + EPS
        if self.mu is None:
            self.mu, self.sd = mu, sd
        else:
            wn = round(1 - RHO, 12)
            self.mu, self.sd = RHO * self.mu + wn * mu, RHO * self.sd + wn * sd
        return self.mu, self.sd


class Lam:
    """E-lam: separate EMA states for routed (R) and rejected (U), mixed per PREREG C.3."""

    def __init__(self, lam):
        self.lam, self.R, self.U = lam, Ema(NMIN), Ema(NMIN)

    def step(self, x, us):
        (mr, sr), (mu_, su) = self.R.step(x, us), self.U.step(x, ~us); a = self.lam
        return a * mr + (1 - a) * mu_, np.sqrt(a * sr ** 2 + (1 - a) * su ** 2 + a * (1 - a) * (mr - mu_) ** 2)


def topq_mask(en, q):
    k = int(round(len(en) * q / 100)); m = np.zeros(len(en), bool); m[np.argsort(en, kind="stable")[:k]] = True
    return m


def new_states(pops, nmin_rej=NMIN):
    s = {}
    for p in pops:
        s[p] = Lam(float(p[3:])) if p.startswith("lam") else Ema(2 if p in REFP else (nmin_rej if p == "rej" else NMIN))
    return s


def pop_mask(p, kn, us, en):
    """labels (kn) only for the ORACLE populations P6 / P7."""
    return {"P1": None, "P2": us, "P6": kn, "P7": ~kn, "rej": ~us, "top25": None if en is None else topq_mask(en, 25),
            "top50": None if en is None else topq_mask(en, 50)}[p]


def calibrate(states, pops, f, y, us, en, mu_src=MU, sd_src=SD, sub=64):
    """K2 affine logits of every population, streaming over batches of 64 in stored order. Returns {pop: logits}, {pop: diag}."""
    n = len(y); kn = y >= 0; out, dg = {}, {}
    for p in pops:
        st = states[p]; c = np.empty_like(f); n0, k0 = (st.R.steps, st.R.skip) if isinstance(st, Lam) else (st.steps, st.skip); u0 = st.U.skip if isinstance(st, Lam) else 0; sh = []
        for i in range(0, n, sub):
            sl = slice(i, i + sub); x = f[sl]
            if isinstance(st, Lam):
                mu, sd = st.step(x, us[sl])
            else:
                m = pop_mask(p, kn[sl], us[sl], None if en is None else en[sl]); mu, sd = st.step(x, m)
                if m is not None:
                    sh.append(float((~kn[sl][m]).mean()) if m.any() else np.nan)
            c[sl] = (x - mu) / sd * sd_src + mu_src
        out[p] = X.to_logit(c)
        if isinstance(st, Lam):
            nb = st.R.steps - n0
            dg[p] = {"skip_R": (st.R.skip - k0) / nb, "skip_U": (st.U.skip - u0) / nb, "size_R": float(np.mean(st.R.sizes[-nb:])), "size_U": float(np.mean(st.U.sizes[-nb:]))}
        else:
            nb = st.steps - n0
            dg[p] = {"skip": (st.skip - k0) / nb, "size": float(np.mean(st.sizes[-nb:])), "unknown_share": float(np.nanmean(sh)) if sh else float((~kn).mean())}
    return out, dg


def dom_metrics(V, y, prefix=""):
    kn = y >= 0; S = np.c_[[X.lse(v) for v in V.values()]].T; ok = np.c_[[v.argmax(1) == y for v in V.values()]].T
    q = P.metrics(S, ok, kn); r = {}
    for j, p in enumerate(V):
        r.update({f"{prefix}{p}|acc": float(q["acc"][j]), f"{prefix}{p}|auroc": float(q["auroc"][j]), f"{prefix}{p}|h": float(q["h"][j])})
    for p in V:  # Dual: argmax K2(P1), energy K2(p) (PREREG C.5)
        if p != "P1" and f"{prefix}P1|acc" in r:
            r[f"{prefix}{p}|D_h"] = float(P.harm(r[f"{prefix}P1|acc"], r[f"{prefix}{p}|auroc"]))
    return r


def raw_energy(L):
    return X.lse(L.astype(np.float64))


# ---------------------------------------------------------------- loading
def load_any(b, st, sd, k):
    z = T2.load_run(b, st, sd, "PO_LR", k)
    if z is None:
        raise FileNotFoundError(f"{st} s{sd} {k}")
    return z["labels"], z["used"].astype(bool), z["logits"]


def bench_of(bn):
    return X.BENCH[bn]


# ---------------------------------------------------------------- checkpoints, io
def ckpt(stage, u, fn):
    p = CK / stage / ("__".join(map(str, u)) + ".npz")
    if p.is_file():
        with np.load(p, allow_pickle=False) as z:
            return json.loads(str(z["rows"]))
    t = time.time(); rows = fn(u)
    p.parent.mkdir(parents=True, exist_ok=True); q = p.with_suffix(".tmp.npz")
    np.savez_compressed(q, rows=json.dumps(rows, default=P.jd)); os.replace(q, p)
    print(f"{time.strftime('%F %T')} {stage} {' '.join(map(str, u))} {time.time() - t:.0f}s load {os.getloadavg()[0]:.1f}", flush=True)
    return rows


def p21_rows(stage, u):
    p = P21CK / stage / ("__".join(map(str, u)) + ".npz")
    with np.load(p, allow_pickle=False) as z:
        return json.loads(str(z["rows"]))


def dump(name, obj):
    OUT.mkdir(parents=True, exist_ok=True); (OUT / name).write_text(json.dumps(obj, indent=1, default=P.jd) + "\n")


def meta(u, di, k):
    return {"benchmark": u[0], "stream": u[1], "group": X.group(u[1]), "seed": u[2], "domain_index": di, "domain": k[3:]}


def fail(msg):
    raise SystemExit("HARD FAIL: " + msg)


# ---------------------------------------------------------------- G1
def g1_unit(u):
    bn, st, sd = u; rows = []
    for di, k in enumerate(X.keys(bn)):
        y, us, L = load_any(bench_of(bn), st, sd, k); kn = y >= 0; f = X.feat(L)
        mk, mu = f[kn].mean(0), f[~kn].mean(0); dl, D, uS = mk - MU, mu - mk, mu - MU
        J = lambda v: v @ JW.T
        r = {**meta(u, di, k), "norm_Delta": float(np.linalg.norm(D)), "norm_delta": float(np.linalg.norm(dl)), "norm_uS": float(np.linalg.norm(uS)),
             "r_u": float(np.linalg.norm(uS) / np.linalg.norm(dl)), "r_u_JW": float(np.linalg.norm(J(uS)) / np.linalg.norm(J(dl))),
             "cos_JW": float(J(D) @ -J(dl) / (np.linalg.norm(J(D)) * np.linalg.norm(J(dl)))), "cos_feat": float(D @ -dl / (np.linalg.norm(D) * np.linalg.norm(dl)))}
        for sp, T in (("feat", lambda v: v), ("JW", J)):
            d2 = float(T(D) @ T(D)); r.update({f"proj_minus_delta_{sp}": float(T(-dl) @ T(D)) / d2, f"proj_uS_{sp}": float(T(uS) @ T(D)) / d2,
                                              f"ratio_delta_{sp}": float(np.linalg.norm(T(dl)) / math.sqrt(d2)), f"ratio_uS_{sp}": float(np.linalg.norm(T(uS)) / math.sqrt(d2))})
        e, pm = P.ent_max(np.array([mu, mk, MU]) @ W.T + B)
        r.update({"H_mu_u": float(e[0]), "H_mu_k": float(e[1]), "H_mu_S": float(e[2]), "pmax_mu_u": float(pm[0]), "pmax_mu_k": float(pm[1]), "pmax_mu_S": float(pm[2]),
                  "pi_u": float((~kn).mean())})
        rows.append(r)
    return rows


def g1(units=None):
    units = units or [(bn, st, sd) for bn in BN for st in X.ST for sd in (1, 2, 3)]
    rows = [r for u in units for r in ckpt("g1", u, g1_unit)]; X.wcsv(OUT / "G1_geometry_per_domain.csv", P.rnd(rows)); out, res = [], {}
    cols = ("r_u", "r_u_JW", "cos_JW", "cos_feat", "proj_minus_delta_feat", "proj_uS_feat", "proj_minus_delta_JW", "proj_uS_JW", "ratio_delta_feat", "ratio_uS_feat",
            "ratio_delta_JW", "ratio_uS_JW", "H_mu_u", "H_mu_k", "H_mu_S", "pmax_mu_u", "pmax_mu_k", "pmax_mu_S", "norm_Delta", "norm_delta", "norm_uS")
    for bn in BN:
        for g, sts in P.groups(bn).items():
            q = [r for r in rows if r["benchmark"] == bn and r["stream"] in sts]
            if not q:
                continue
            rec = {"benchmark": bn, "group": g, "n_rows": len(q)}
            for c in cols:
                v = np.array([r[c] for r in q]); rec.update({f"{c}_median": float(np.median(v)), f"{c}_q25": float(np.percentile(v, 25)), f"{c}_q75": float(np.percentile(v, 75))})
            rec["share_r_u_below_0.5"] = float(np.mean([r["r_u"] < 0.5 for r in q])); rec["share_cos_above_0.7"] = float(np.mean([r["cos_JW"] > 0.7 for r in q]))
            rec["share_H_mu_u_above_H_mu_k"] = float(np.mean([r["H_mu_u"] > r["H_mu_k"] for r in q])); out.append(rec)
        f = next(o for o in out if o["benchmark"] == bn and o["group"] == "far")
        res[bn] = {"median_r_u_far": f["r_u_median"], "median_cos_far": f["cos_JW_median"], "pass_r_u": f["r_u_median"] < 0.5, "pass_cos": f["cos_JW_median"] > 0.7}
    res["Q6"] = {"pass": all(res[bn]["pass_r_u"] and res[bn]["pass_cos"] for bn in BN), "rule": "median r_u < 0.5 and median cos(JWDelta, -JWdelta) > 0.7, far, both benchmarks"}
    X.wcsv(OUT / "G1_geometry.csv", P.rnd(out)); dump("G1_rules.json", res); fig_g1(rows)
    return res


BLUE, ORANGE, AQUA, GREY = "#257de0", "#f47230", "#00b894", "#8a8a8a"


def fig_g1(rows):
    plt = P.plt_(); fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.6))
    for bn, col, mk in (("imagenet_c", BLUE, "o"), ("laion_c", ORANGE, "s")):
        for g, a in (("far", 0.55), ("near", 0.55)):
            q = [r for r in rows if r["benchmark"] == bn and r["stream"] in X.CONF[bn] and X.group(r["stream"]) == g]
            kw = dict(s=7, lw=0.4, alpha=a, marker=mk)
            ax[0].scatter([r["r_u"] for r in q], [r["cos_JW"] for r in q], color=col if g == "far" else "white", edgecolors=col, label=f"{P.LABEL[bn]}, {g}", **kw)
            ax[1].scatter([r["H_mu_k"] for r in q], [r["H_mu_u"] for r in q], color=col if g == "far" else "white", edgecolors=col, **kw)
            ax[2].scatter([r["ratio_delta_JW"] for r in q], [r["ratio_uS_JW"] for r in q], color=col if g == "far" else "white", edgecolors=col, **kw)
    ax[0].axvline(0.5, color=GREY, lw=0.7, ls="--"); ax[0].axhline(0.7, color=GREY, lw=0.7, ls="--")
    ax[0].set_xlabel("r_u = ‖μ_u − μ_S‖ / ‖δ‖"); ax[0].set_ylabel("cos(JWΔ, −JWδ)"); ax[0].set_xlim(0, None); ax[0].set_title("Q6 region: r_u < 0.5, cos > 0.7", fontsize=8)
    lo = min(min(r["H_mu_k"] for r in rows), min(r["H_mu_u"] for r in rows)); ax[1].plot([lo, 1], [lo, 1], color=GREY, lw=0.7, ls="--")
    ax[1].set_xlabel("normalised entropy at μ_k"); ax[1].set_ylabel("normalised entropy at μ_u"); ax[1].set_title("entropy at the class means", fontsize=8)
    m = max(max(r["ratio_delta_JW"], r["ratio_uS_JW"]) for r in rows); ax[2].plot([0, m], [0, m], color=GREY, lw=0.7, ls="--")
    ax[2].set_xlabel("‖JWδ‖ / ‖JWΔ‖"); ax[2].set_ylabel("‖JW(μ_u − μ_S)‖ / ‖JWΔ‖"); ax[2].set_title("Δ = −δ + (μ_u − μ_S)", fontsize=8)
    h, l = ax[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=4, frameon=False, fontsize=7.5); fig.tight_layout(rect=(0, 0.1, 1, 1))
    for e in ("png", "pdf"):
        fig.savefig(OUT / f"F22_1_geometry.{e}", dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------- N1
SC = ("energy", "msp", "maxlogit")
NDIR = ("-Delta", "+Delta")


def n1_unit(u):
    bn, st, sd = u; rows = []; R = P.Refs(bn, st, sd, ["w0", "w1"]); NR = P.NR
    rr = X.unit_rng(bn, st, sd, "P21|C2|rand")
    for di, k in enumerate(X.keys(bn)):
        d = P.Dom(bn, st, sd, k); refs = R(d); n = len(d.y)
        rand = rr.standard_normal((NR, W.shape[1])); xk = d.f[d.kn]
        for _ in range(NR):
            rr.permutation(len(xk))  # data-random draws of PART 21 C2: consumed, not used (PREREG C.11)
        jD, jr = P.jn(d.D), P.jn(rand)
        m0, _, _ = P.State(0)(d.fb, refs["w0"][0]); m1, _, _ = P.State(0)(d.fb, refs["w1"][0])
        ns = 1 + len(P.AS) * (2 + NR) + 1
        Sc = {s: np.empty((n, ns)) for s in SC}; Nm = np.empty((n, ns))
        for t in range(d.nb):
            i = slice(64 * t, 64 * t + 64); e = d.ev(t); z = d.zb[t]
            b = (MU - m0[t]) @ W.T; dirs = np.concatenate([[-d.D[t], d.D[t]], rand * (jD[t] / jr)[:, None]]); Z = dirs @ W.T
            s = np.concatenate([b[None]] + [b + a * Z for a in P.AS] + [((MU - m1[t]) @ W.T)[None]])
            en = e.scores(s); ml = (z[:, None, :] + s[None]).max(2)
            Sc["energy"][i], Sc["maxlogit"][i], Sc["msp"][i] = en, ml, np.exp(ml - en)
            Nm[i] = np.sqrt(np.maximum((z ** 2).sum(1)[:, None] + 2 * z @ s.T + (s ** 2).sum(1)[None], 0))
        r = {**meta(u, di, k)}
        nk, nu = Nm[d.kn].mean(0), Nm[~d.kn].mean(0)
        r.update({"norm_known_base": float(nk[0]), "norm_unknown_base": float(nu[0])})
        for sc in SC:
            au = P.auc_cols(Sc[sc], d.kn); b0 = au[0]; r[f"{sc}|auroc_base"] = float(b0)
            for ia, a in enumerate(P.AS):
                o = 1 + ia * (2 + NR)
                for j, dr in enumerate(NDIR):
                    r[f"{sc}|{dr}|{a:g}"] = float(au[o + j] - b0)
                    if sc == "energy":
                        r[f"dnorm_known|{dr}|{a:g}"], r[f"dnorm_unknown|{dr}|{a:g}"] = float(nk[o + j] - nk[0]), float(nu[o + j] - nu[0])
                rv = au[o + 2:o + 2 + NR] - b0; r[f"{sc}|random|{a:g}"] = float(np.median(rv))
                if sc == "energy":
                    r[f"dnorm_known|random|{a:g}"] = float(np.median(nk[o + 2:o + 2 + NR] - nk[0])); r[f"dnorm_unknown|random|{a:g}"] = float(np.median(nu[o + 2:o + 2 + NR] - nu[0]))
                if a == 1.0:
                    r[f"{sc}|D"] = r[f"{sc}|-Delta|1"] - r[f"{sc}|random|1"]; r[f"{sc}|beaten"] = float((rv < au[o] - b0).mean())
            r[f"{sc}|R3"] = float(au[-1] - b0)
        r.update({"dnorm_known|w1": float(nk[-1] - nk[0]), "dnorm_unknown|w1": float(nu[-1] - nu[0])})
        rows.append(r)
    return rows


def n1_gate(units, rows):
    """G-N1: energy D and R3 equal PART 21 C2 / C3 checkpoint rows (unrounded)."""
    dD, dR, n = 0.0, 0.0, 0
    for u in units:
        c2 = p21_rows("c2", u); c3 = p21_rows("c3", u)
        a = {(r["domain_index"], r["direction"], r["a"]): r for r in c2 if r["moments"] == "batch"}
        b = {(r["domain_index"], r["ref"]): r for r in c3 if r["moments"] == "batch" and r["transform"] == "CO"}
        for r in rows:
            if (r["benchmark"], r["stream"], r["seed"]) != u:
                continue
            di = r["domain_index"]; D = a[(di, "-Delta", 1.0)]["dauroc"] - a[(di, "random", 1.0)]["dauroc"]
            dD = max(dD, abs(r["energy|D"] - D), abs(r["energy|+Delta|1"] - a[(di, "+Delta", 1.0)]["dauroc"]))
            dR = max(dR, abs(r["energy|R3"] - (b[(di, "w1")]["auroc"] - b[(di, "w0")]["auroc"]))); n += 1
    return {"domains": n, "max_abs_diff_D_and_plusDelta": dD, "max_abs_diff_R3": dR, "pass": dD <= 1e-9 and dR <= 1e-9 and n > 0}


def n1(units=None):
    units = units or P.UNITS; rows = [r for u in units for r in ckpt("n1", u, n1_unit)]; X.wcsv(OUT / "N1_scores.csv", P.rnd(rows))
    gate = n1_gate(units, rows); res = {"G-N1": gate}
    if not gate["pass"]:
        dump("N1_rules.json", res); fail(f"G-N1 {gate}")
    summ = []
    for bn in BN:
        rb = [r for r in rows if r["benchmark"] == bn]
        for g, sts in P.groups(bn).items():
            q = P.sel(rb, sts)
            if not q:
                continue
            for sc in SC:
                for m in [f"{sc}|D", f"{sc}|R3"] + [f"{sc}|{dr}|{a:g}" for dr in NDIR + ("random",) for a in P.AS]:
                    summ.append({"benchmark": bn, "group": g, "score": sc, "quantity": m.split("|", 1)[1], **P.summarise(q, m, g)})
            for m in [f"dnorm_{kk}|{dr}|{a:g}" for kk in ("known", "unknown") for dr in NDIR + ("random",) for a in P.AS] + ["dnorm_known|w1", "dnorm_unknown|w1"]:
                summ.append({"benchmark": bn, "group": g, "score": "logit norm", "quantity": m, **P.summarise(q, m, g)})
            for c in ("norm_known_base", "norm_unknown_base"):
                summ.append({"benchmark": bn, "group": g, "score": "logit norm", "quantity": c, "mean": float(np.mean(list(P.unit_means(q, c).values())))})
        f = lambda sc, qn, g="far": next(s for s in summ if (s["benchmark"], s["group"], s["score"], s["quantity"]) == (bn, g, sc, qn))
        res[bn] = {f"D_{sc}": f(sc, "D") for sc in SC}
        res[bn].update({f"R3_{sc}": f(sc, "R3") for sc in SC}); res[bn].update({f"near_D_{sc}": f(sc, "D", "near") for sc in SC})
        res[bn]["Q5"] = {**f("msp", "D"), "ci_pass": f("msp", "D")["ci_lo"] > 0}
    X.wcsv(OUT / "N1_summary.csv", P.rnd(summ)); dump("N1_rules.json", res)
    return {bn: res[bn]["Q5"] for bn in BN}


# ---------------------------------------------------------------- M1 (and the shared replay used by S1 / H1)
def replay_unit(u, pops=POPS, b=None, dino=False):
    """one stream x seed: every population, per domain metrics (+ diagnostics). b: bench dict (default X.BENCH[u[0]])."""
    bn, st, sd = u; b = b or bench_of(bn); S = new_states(pops); rows = []
    for di, k in enumerate(X.keys(bn) if bn in X.BENCH else [f"{i:02d}_{c}" for i, c in enumerate(T2.CORR_C)]):
        y, us, L = load_any(b, st, sd, k); f = X.feat(L); V, dg = calibrate(S, pops, f, y, us, raw_energy(L))
        r = {**meta(u, di, k), "n": len(y), "pi_u": float((y < 0).mean()), "route_rate": float(us.mean()), **dom_metrics(V, y)}
        for p, v in dg.items():
            r.update({f"{p}|{c}": x for c, x in v.items()})
        rows.append(r)
    return rows


def gate_ref(units, rows):
    """G-ref: P1 / P2 / P6 / P7 = PART 21 S0 checkpoint rows (unrounded) for every unit PART 21 computed."""
    dv, n = 0.0, 0
    for u in units:
        p = P21CK / "s0" / ("__".join(map(str, u)) + ".npz")
        if not p.is_file():
            continue
        ref = {r["domain_index"]: r for r in p21_rows("s0", u)}
        for r in rows:
            if (r["benchmark"], r["stream"], r["seed"]) == u:
                n += 1; dv = max(dv, max(abs(r[f"{q}|{c}"] - ref[r["domain_index"]][f"{q}_{c}"]) for q in REFP for c in ("acc", "auroc", "h")))
    return {"domains": n, "max_abs_diff": dv, "pass": dv <= 1e-9 and n > 0}


def gate_lam0_dual(rows):
    d = max(max(abs(r[f"lam0|{c}"] - r[f"rej|{c}"]) for c in ("acc", "auroc", "h", "D_h")) for r in rows)
    return {"max_abs_diff_lam0_vs_rej": d, "pass": d == 0.0}


def config_value(r, c, m="h"):
    p, md = c.split("|")
    if m == "h":
        return r[f"{p}|h"] if md == "S" else r[f"{p}|D_h"]
    if m == "acc":
        return r[f"{p}|acc"] if md == "S" else r["P1|acc"]
    return r[f"{p}|auroc"]


def m1dev():
    rows = ckpt("m1dev", DEV, replay_unit); g = {"G-ref": gate_ref([DEV], rows), "G-lam0": gate_lam0_dual(rows)}
    # G-P3: E-rej with the K2X threshold 2 = posthoc E4 P3 (already-seen arm, PREREG B)
    S = new_states(["rej"], nmin_rej=2); dv = 0.0
    ref = {x["domain_index"]: x for x in json.loads((PH.OUT / f"{DEV[0]}__{DEV[1]}__s{DEV[2]}.json").read_text())["rows"] if (x["experiment"], x["arm"]) == ("E4", "P3")}
    for di, k in enumerate(X.keys(DEV[0])):
        y, us, L = load_any(bench_of(DEV[0]), DEV[1], DEV[2], k); V, _ = calibrate(S, ["rej"], X.feat(L), y, us, None); q = dom_metrics(V, y)
        dv = max(dv, *(abs(q[f"rej|{c}"] - ref[di][c]) for c in ("acc", "auroc", "h")))
    g["G-P3"] = {"max_abs_diff": dv, "pass": dv <= 1e-6}
    if not all(x["pass"] for x in g.values()):
        dump("M1_dev_gates.json", g); fail(str(g))
    out = []
    for c in CONFIGS + [f"{p}|{m}" for p in ("P2", "P6", "P7") for m in MODES] + ["P1|S"]:
        rec = {"config": c, "population": NAME[c.split("|")[0]], "mode": MODE[c.split("|")[1]], "domains": len(rows)}
        for m in ("acc", "auroc", "h"):
            rec[m] = float(np.mean([config_value(r, c, m) if c != "P1|S" else r[f"P1|{m}"] for r in rows]))
        rec["dH_vs_P1"] = rec["h"] - float(np.mean([r["P1|h"] for r in rows]))
        p = c.split("|")[0]
        if p in EST or p in ("P2", "P6", "P7"):
            for d_ in ("skip", "size", "unknown_share", "skip_R", "skip_U", "size_R", "size_U"):
                if f"{p}|{d_}" in rows[0]:
                    rec[d_] = float(np.mean([r[f"{p}|{d_}"] for r in rows]))
        out.append(rec)
    X.wcsv(OUT / "M1_dev.csv", P.rnd(out))
    est = [o for o in out if o["config"] in CONFIGS]
    best = max(est, key=lambda o: (o["h"], -CONFIGS.index(o["config"])))
    bt = max([o for o in est if o["config"] in TOPQ], key=lambda o: (o["h"], -CONFIGS.index(o["config"])))
    # exact ties (< 1e-9) -> list order (PREREG C.7)
    best = next(o for o in est if best["h"] - o["h"] < 1e-9); bt = next(o for o in est if o["config"] in TOPQ and bt["h"] - o["h"] < 1e-9)
    sel = {"selected": best["config"], "selected_dev_H": best["h"], "topq_transfer": bt["config"], "topq_dev_H": bt["h"], "P1_dev_H": out[-1]["h"],
           "dev_unit": list(DEV), "gates": g, "ranking": [(o["config"], o["h"]) for o in sorted(est, key=lambda o: -o["h"])]}
    dump("M1_selection.json", sel)
    return sel


def selection():
    s = json.loads((OUT / "M1_selection.json").read_text())
    txt = subprocess.run(["git", "show", f"HEAD:research_integration/port_5080/PACE_FINAL/22_method/PREREG_PART22.md"], cwd=X.REPO, capture_output=True, text=True).stdout
    if "A22-sel" not in txt or s["selected"] not in txt:
        fail("A22-sel is not committed in PREREG_PART22.md (PREREG §1.7)")
    return s


def derived(rows, c, base="P1|S"):
    """per-domain rows with acc/auroc/h of config c and its difference to P1."""
    out = []
    for r in rows:
        x = {k: r[k] for k in ("benchmark", "stream", "group", "seed", "domain", "domain_index")}
        for m in ("acc", "auroc", "h"):
            v = config_value(r, c, m) if c != "P1|S" else r[f"P1|{m}"]; x[m] = v; x[f"d{m}"] = v - r[f"P1|{m}"]
        out.append(x)
    return out


def level(q, m, g):
    U = P.unit_means(q, m); v = np.array(list(U.values())); r = {"mean": float(v.mean())}
    if g in ("far", "all") and len({k[0] for k in U}) > 1:
        b = X.boot(P.cluster(U)); r.update(lo=b["ci_lo"], hi=b["ci_hi"])
    return r


def table(rows, bn, configs, groups):
    """level + difference to P1 per config and group, HC per PREREG C.6."""
    out = []
    for g, sts in groups.items():
        rb = P.sel([r for r in rows if r["benchmark"] == bn], sts)
        if not rb:
            continue
        p1 = {m: level(derived(rb, "P1|S"), m, g)["mean"] for m in ("acc", "auroc", "h")}
        for c in configs:
            q = derived(rb, c); rec = {"benchmark": bn, "group": g, "config": c, "population": NAME[c.split("|")[0]], "mode": MODE[c.split("|")[1]], "n_units": len(P.unit_means(q, "h"))}
            for m in ("acc", "auroc", "h"):
                lv = level(q, m, g); rec[m] = lv["mean"]; rec[f"{m}_lo"], rec[f"{m}_hi"] = lv.get("lo"), lv.get("hi")
                s = P.summarise(q, f"d{m}", g); rec.update({f"d{m}": s["mean"], f"d{m}_lo": s.get("ci_lo"), f"d{m}_hi": s.get("ci_hi"), f"d{m}_p": s.get("p"),
                                                          f"d{m}_wins": s["wins"], f"d{m}_losses": int(sum(v < 0 for v in P.unit_means(q, f"d{m}").values())),
                                                          f"d{m}_sign": f"{s.get('sign_pos')}/{s.get('sign_n')} p {s.get('sign_p'):.3g}" if "sign_pos" in s else None})
            p7 = level(derived(rb, "P7|" + c.split("|")[1]), "h", g)["mean"]; p7a = level(derived(rb, "P7|S"), "auroc", g)["mean"]
            for m, den in (("auroc", p7a - p1["auroc"]), ("h", p7 - p1["h"])):
                rec[f"HC_{m}"] = (rec[m] - p1[m]) / den if abs(den) >= 0.05 else None; rec[f"P7_minus_P1_{m}"] = den
            p = c.split("|")[0]
            for d_ in ("skip", "size", "unknown_share", "skip_R", "skip_U", "size_R", "size_U"):
                if f"{p}|{d_}" in rb[0]:
                    rec[d_] = float(np.mean([r[f"{p}|{d_}"] for r in rb]))
            out.append(rec)
    return out


ALLC = CONFIGS + ["P2|S", "P2|D", "P6|S", "P6|D", "P7|S", "P7|D"]


def m1test():
    s = selection(); units = TEST + DESC; rows = [r for u in units for r in ckpt("m1test", u, replay_unit)]
    g = {"G-ref": gate_ref(units, rows), "G-lam0": gate_lam0_dual(rows)}
    if not all(x["pass"] for x in g.values()):
        dump("M1_gates.json", g); fail(str(g))
    test = [r for r in rows if (r["benchmark"], r["stream"], r["seed"]) in set(TEST)]
    X.wcsv(OUT / "M1_test.csv", P.rnd(test)); X.wcsv(OUT / "M1_places365_s23_descriptive.csv", P.rnd([r for r in rows if r not in test]))
    summ = []
    for bn in BN:
        gr = {k: v for k, v in P.groups(bn).items() if k != "places365_dev"}
        summ += table(test, bn, ALLC, gr)
    summ += [{**x, "group": "places365 s2-3 (descriptive)"} for x in table([r for r in rows if r not in test], "imagenet_c", ALLC, {"all": ["places365"]})]
    X.wcsv(OUT / "M1_summary.csv", P.rnd(summ)); res = {"selected": s["selected"], "gates": g}
    for bn in BN:
        f = lambda c, gg: next(x for x in summ if (x["benchmark"], x["group"], x["config"]) == (bn, gg, c))
        a = f(s["selected"], "all"); far = f(s["selected"], "far")
        res[bn] = {"Q1": {"dH": a["dh"], "ci": [a["dh_lo"], a["dh_hi"]], "p": a["dh_p"], "wins": a["dh_wins"], "losses": a["dh_losses"], "n_units": a["n_units"],
                          "ci_pass": a["dh_lo"] > 0},
                   "Q2": {"HC_auroc_far": far["HC_auroc"], "pass": far["HC_auroc"] is not None and far["HC_auroc"] >= 0.30},
                   "far": {k: far[k] for k in ("dh", "dh_lo", "dh_hi", "dh_wins", "dh_losses", "dauroc", "dacc", "HC_h")},
                   "near": {k: f(s["selected"], "near")[k] for k in ("dh", "dh_sign", "dauroc", "dauroc_sign", "HC_auroc")},
                   "Q7": {c: {"dacc_D_minus_S": f(c + "|D", "all")["acc"] - f(c + "|S", "all")["acc"], "dh_D_minus_S": f(c + "|D", "all")["h"] - f(c + "|S", "all")["h"]} for c in EST}}
    dump("M1_rules.json", res); fig_m1(summ)
    return {bn: res[bn]["Q1"] for bn in BN}


def fig_m1(summ):
    plt = P.plt_(); fig, ax = plt.subplots(2, 3, figsize=(7.2, 4.6), sharex=True); xs = np.arange(len(EST))
    for i, bn in enumerate(BN):
        for j, (m, nm) in enumerate((("auroc", "ΔAUROC vs P1 (pp)"), ("h", "ΔH vs P1 (pp)"), ("acc", "ΔACC vs P1 (pp)"))):
            x = ax[i, j]; g = "far" if m == "auroc" else "all"
            for o, md, col, mk in ((-0.12, "S", BLUE, "o"), (0.12, "D", ORANGE, "s")):
                if m == "auroc" and md == "D":
                    continue
                q = [next(s for s in summ if (s["benchmark"], s["group"], s["config"]) == (bn, g, f"{p}|{md}")) for p in EST]
                v = np.array([s[f"d{m}"] for s in q]); lo = np.array([s[f"d{m}_lo"] for s in q]); hi = np.array([s[f"d{m}_hi"] for s in q])
                x.errorbar(xs + (0 if m == "auroc" else o), v, yerr=[v - lo, hi - v], fmt=mk, ms=4.5, color=col, mec="white", mew=0.5, lw=1.1, capsize=0, label=MODE[md])
                p7 = next(s for s in summ if (s["benchmark"], s["group"], s["config"]) == (bn, g, f"P7|{md}"))[f"d{m}"]
                x.axhline(p7, color=col, lw=0.8, ls="--")
            x.axhline(0, color=P.MUT, lw=0.6); x.set_title(f"{P.LABEL[bn]}, {g}" + (" (dashed: P7 oracle)" if j < 2 else ""), fontsize=8)
            if j == 0:
                x.set_ylabel(nm)
            else:
                x.set_ylabel(nm)
            x.set_xticks(xs); x.set_xticklabels([NAME[p].replace("E-", "") for p in EST], rotation=30, fontsize=7)
    h, l = ax[0, 1].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=2, frameon=False, fontsize=8); fig.tight_layout(rect=(0, 0.05, 1, 1))
    for e in ("png", "pdf"):
        fig.savefig(OUT / f"F22_2_headroom.{e}", dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------- S1
def closed_unit(u):
    nm, sd = u; root, tags, ks = P.closed_sets()[nm]; pops = ["P1", "P2"] + list(POPS[4:]); S = new_states(pops); rows = []
    for di, k in enumerate(ks):
        z = np.load(root / tags[sd] / "places365/PO_LR" / k / "outputs.npz"); y, us, L = z["labels"], z["used"].astype(bool), z["logits"]; assert (y >= 0).all()
        V, dg = calibrate(S, pops, X.feat(L), y, us, raw_energy(L))
        r = {"dataset": nm, "seed": sd, "domain_index": di, "domain": k[3:], "n": len(y), "route_rate": float(us.mean())}
        r.update({f"{p}|acc": 100 * float((v.argmax(1) == y).mean()) for p, v in V.items()})
        for p, v in dg.items():
            r.update({f"{p}|{c}": x for c, x in v.items() if c != "unknown_share"})
        rows.append(r)
    return rows


def ratio_bench(r):
    from research_integration.port_5080.pace_final import part20_x6 as X6
    return X6.bench(X6.RK[r])


def s1():
    s = selection(); sc = s["selected"]; out = {}
    cs = [(nm, sd) for nm in P.closed_sets() for sd in (1, 2, 3)]; blocked = []
    crow = []
    for u in cs:
        root, tags, ks = P.closed_sets()[u[0]]
        if not all((root / tags[u[1]] / "places365/PO_LR" / k / "outputs.npz").is_file() for k in ks):
            blocked.append(list(u)); continue
        crow += ckpt("s1closed", u, closed_unit)
    X.wcsv(OUT / "S1_closedset_per_domain.csv", P.rnd(crow))
    cl = []
    for nm in P.closed_sets():
        q = [r for r in crow if r["dataset"] == nm]
        if not q:
            continue
        sm = {sd: {c: float(np.mean([r[f"{c.split('|')[0]}|acc"] if c.endswith("|S") else r["P1|acc"] for r in q if r["seed"] == sd])) for c in ["P1|S"] + CONFIGS + ["P2|S"]}
              for sd in sorted({r["seed"] for r in q})}
        rec = {"dataset": nm, "seeds": len(sm), "domains_per_seed": len(q) // len(sm), "P1_acc": float(np.mean([v["P1|S"] for v in sm.values()]))}
        for c in CONFIGS + ["P2|S"]:
            d = [v[c] - v["P1|S"] for v in sm.values()]; rec[f"dacc|{c}"] = float(np.mean(d)); rec[f"dacc_min_seed|{c}"] = float(min(d))
        for p in EST:
            for d_ in ("skip", "size", "skip_R", "skip_U", "size_R", "size_U"):
                if f"{p}|{d_}" in q[0]:
                    rec[f"{p}|{d_}"] = float(np.mean([r[f"{p}|{d_}"] for r in q]))
        cl.append(rec)
    X.wcsv(OUT / "S1_closedset.csv", P.rnd(cl)); cm = float(np.mean([r[f"dacc|{sc}"] for r in cl]))
    out["closed"] = {"selected": sc, "mean_5_datasets_dacc": cm, "per_dataset": {r["dataset"]: r[f"dacc|{sc}"] for r in cl}, "datasets": len(cl), "blocked": blocked, "pass": cm >= -0.10 and len(cl) == 5}
    # unknown ratio
    avail = {}
    for r in RATIOS:
        b = ratio_bench(r)
        for sd in (1, 2, 3):
            avail[(r, sd)] = all((b["runs"] / b["tags"][sd] / st / "PO_LR" / k / "outputs.npz").is_file() for st in X.ST for k in X.keys("imagenet_c"))
    seeds = [1] + [sd for sd in (2, 3) if all(avail[(r, sd)] for r in RATIOS)]
    rrows = []
    for r in RATIOS:
        b = ratio_bench(r)
        for st in X.ST:
            for sd in seeds:
                rrows += [{**x, "ratio": r} for x in ckpt("s1ratio", (f"r{r:g}", st, sd), lambda u, b=b: replay_unit(("imagenet_c", u[1], u[2]), b=b))]
    X.wcsv(OUT / "S1_ratio_per_domain.csv", P.rnd(rrows)); rt = []
    for r in RATIOS:
        for sset, sl in (("seed 1", [1]), (f"seeds {','.join(map(str, seeds))}", seeds)):
            for gn, sts in (("5 confirmatory", X.ST[1:]), ("6 streams", X.ST), ("far (conf.)", [x for x in X.ST[1:] if x in X.FAR]), ("near", list(X.NEAR))):
                q = [x for x in rrows if x["ratio"] == r and x["seed"] in sl and x["stream"] in sts]
                if not q:
                    continue
                rec = {"ratio": r, "seeds": sset, "streams": gn, "n_units": len({(x["stream"], x["seed"]) for x in q}), "P1_h": float(np.mean(list(P.unit_means(q, "P1|h").values())))}
                for c in CONFIGS + ["P2|S", "P7|S", "P7|D"]:
                    dq = derived(q, c)
                    for m in ("h", "acc", "auroc"):
                        rec[f"d{m}|{c}"] = float(np.mean(list(P.unit_means(dq, f"d{m}").values())))
                    if gn == "5 confirmatory" and len(sl) > 1:
                        bb = X.boot(P.cluster(P.unit_means(dq, "dh"))); rec[f"dh_lo|{c}"], rec[f"dh_hi|{c}"] = bb["ci_lo"], bb["ci_hi"]
                for p in EST:
                    for d_ in ("size", "skip", "unknown_share", "skip_R", "skip_U", "size_R", "size_U"):
                        if f"{p}|{d_}" in q[0]:
                            rec[f"{p}|{d_}"] = float(np.mean([x[f"{p}|{d_}"] for x in q]))
                rt.append(rec)
    X.wcsv(OUT / "S1_ratio.csv", P.rnd(rt))
    f = next(x for x in rt if (x["ratio"], x["seeds"], x["streams"]) == (0.1, "seed 1", "5 confirmatory"))
    f6 = next(x for x in rt if (x["ratio"], x["seeds"], x["streams"]) == (0.1, "seed 1", "6 streams"))
    out["ratio"] = {"seeds_used": seeds, "availability": {f"{k[0]}|s{k[1]}": v for k, v in avail.items()}, "r0.10_seed1_5conf_dh": f[f"dh|{sc}"], "r0.10_seed1_6streams_dh": f6[f"dh|{sc}"],
                    "pass": f[f"dh|{sc}"] >= -0.10}
    out["Q3"] = {"pass": out["closed"]["pass"] and out["ratio"]["pass"]}
    dump("S1_rules.json", out)
    return out


# ---------------------------------------------------------------- H1
def h1():
    s = selection(); rows = [r for u in I1 for r in ckpt("h1", u, replay_unit)]; X.wcsv(OUT / "H1_per_domain.csv", P.rnd(rows))
    summ = table(rows, "laion_c_i1", ALLC, P.groups("laion_c_i1")); X.wcsv(OUT / "H1_heldout.csv", P.rnd(summ))
    a = next(x for x in summ if (x["group"], x["config"]) == ("all", s["selected"]))
    res = {"selected": s["selected"], "Q4": {"dH": a["dh"], "ci": [a["dh_lo"], a["dh_hi"]], "p": a["dh_p"], "wins": a["dh_wins"], "losses": a["dh_losses"], "n_units": a["n_units"],
                                           "ci_pass": a["dh_lo"] > 0, "wins_pass": a["dh_wins"] >= 12}}
    ref = {(x["stream"], int(x["seed"]), int(x["domain_index"]), x["arm"]): x for x in P.rd(X.MIR / "23_laion_i1_population/X7_per_domain.csv")}
    dv = max(abs(r[f"{q}|{c}"] - float(ref[(r["stream"], r["seed"], r["domain_index"], q)][c])) for r in rows for q in ("P1", "P2", "P6", "P7")
             if (r["stream"], r["seed"], r["domain_index"], q) in ref for c in ("acc", "auroc", "h"))
    res["G-ref-i1"] = {"reference": "23_laion_i1_population/X7_per_domain.csv (PART 20 X7)", "max_abs_diff": dv, "pass": dv <= 1e-6}
    res["P1_mean_h"] = a["h"] - a["dh"]; dump("H1_rules.json", res)
    if not res["G-ref-i1"]["pass"]:
        fail(f"G-ref-i1 {dv}")
    return res["Q4"]


# ---------------------------------------------------------------- T1
K2P = Path(os.environ.get("K2P_ROOT", str(Path(os.environ.get("VRDD_5080_ROOT", "")) / "K2_PLUGIN")))
PTIERS = {"B1": ("imagenet_c", 1, T2.CORR_C), "B2": ("laion_c", 1, T2.CORR_L), "B3s2": ("imagenet_c", 2, T2.CORR_C), "B3s3": ("imagenet_c", 3, T2.CORR_C)}
PSTREAM = {"places365": "places365", "textures": "textures", "inaturalist": "inaturalist", "sun": "sun", "ssb_hard": "ssb-hard", "ninco": "ninco_ood_classes"}
PMETH = ("ostta", "eataunient", "doco")


def pace_unit(u, cfg):
    bn, st, sd = u; p, md = cfg.split("|"); pops = ["P1", p]; S = new_states(pops); Fp, Fe = X.Fuse(), X.Fuse(); rows = []
    for di, k in enumerate(X.keys(bn)):
        d = X.load(bn, st, sd, k, ("L1", "Ld")); y, L, Ld = d["y"], d["L1"], d["Ld"]
        V, dg = calibrate(S, pops, X.feat(L), y, d["used1"], raw_energy(L))
        cp, sp = Fp(V["P1"], Ld); ce, se = Fe(V[p], Ld)
        r = {**meta(u, di, k), **{f"PACE|{m}": v for m, v in X.met(cp, sp, y).items()}, **{f"est|{m}": v for m, v in X.met(ce if md == "S" else cp, se, y).items()}}
        rows.append(r)
    return rows


def plugin_unit(u, cfg):
    m, tier, st = u; bn, sd, corr = PTIERS[tier]; p, md = cfg.split("|"); d = K2P / "runs" / bn / m / f"s{sd}" / PSTREAM[st]
    if not (d / "STREAM.json").is_file():
        return []
    sm = np.load(K2P / "source_moments.npz"); mu, sdv = sm["mu_A0"], sm["sd_A0"]; S = new_states(["P1", p]); rows = []
    for i, c in enumerate(corr):
        z = np.load(d / f"{i:02d}_{c}.npz"); L, y = z["logits"], z["labels"]; us = np.ones(len(y), bool)
        V, dg = calibrate(S, ["P1", p], X.feat(L), y, us, raw_energy(L), mu_src=mu, sd_src=sdv)
        q = dom_metrics(V, y); M = X.met(L, X.lse(L.astype(np.float64)), y)
        r = {"method": m, "tier": tier, "benchmark": bn, "stream": st, "group": X.group(st), "seed": sd, "domain_index": i, "domain": c,
             **{f"M|{k}": v for k, v in M.items()}, "M+K2|acc": q["P1|acc"], "M+K2|auroc": q["P1|auroc"], "M+K2|h": q["P1|h"],
             "est|acc": q[f"{p}|acc"] if md == "S" else q["P1|acc"], "est|auroc": q[f"{p}|auroc"], "est|h": q[f"{p}|h"] if md == "S" else q[f"{p}|D_h"]}
        rows.append(r)
    return rows


def t1():
    s = selection(); cfg, tq = s["selected"], s["topq_transfer"]; res = {"selected": cfg, "topq_transfer": tq}; out = []
    units = TEST + [u for u in I1 if (X.BENCH["laion_c_i1"]["dino"] / u[1]).is_dir()]
    prow = [r for u in units for r in ckpt(f"t1pace_{cfg.replace('|', '_')}", u, lambda u: pace_unit(u, cfg))]
    ref = {(x["benchmark"], x["ood"], int(x["seed"]), int(x["domain_position"])): float(x["H"]) for x in P.rd(X.MIR / "01_main/main_results_per_domain.csv") if x["arm"] == "M5"}
    dv = max(abs(r["PACE|h"] - ref[(r["benchmark"], r["stream"], r["seed"], r["domain_index"])]) for r in prow if r["benchmark"] in BN)
    res["G-PACE"] = {"max_abs_diff_vs_01_main_M5": dv, "pass": dv <= 1e-6}
    if not res["G-PACE"]["pass"]:
        dump("T1_rules.json", res); fail("G-PACE")
    for r in prow:
        for m in ("acc", "auroc", "h"):
            r[f"d{m}"] = r[f"est|{m}"] - r[f"PACE|{m}"]
    X.wcsv(OUT / "T1_pace_per_domain.csv", P.rnd(prow))
    for bn in BN + ("laion_c_i1",):
        for g, sts in P.groups(bn).items():
            if g == "places365_dev":
                continue
            q = P.sel([r for r in prow if r["benchmark"] == bn], sts)
            if q:
                out.append({"system": "PACE full", "variant": cfg, "benchmark": bn, "group": g, "baseline": "PACE",
                            **{f"base_{m}": float(np.mean(list(P.unit_means(q, f"PACE|{m}").values()))) for m in ("acc", "auroc", "h")},
                            **{f"{m}_{k}": v for m in ("dacc", "dauroc", "dh") for k, v in P.summarise(q, m, g).items() if k in ("mean", "ci_lo", "ci_hi", "wins", "n_units", "sign_pos", "sign_n", "sign_p")}})
    # plug-in
    PU = [(m, t, st) for m in PMETH for t in PTIERS for st in X.ST]
    qrow = [r for u in PU for r in ckpt(f"t1plug_{tq.replace('|', '_')}", u, lambda u: plugin_unit(u, tq))]
    ref = {(x["method"], x["tier"], x["stream"], x["domain"]): float(x["H"]) for x in P.rd(X.MIR / "10_k2_plugin/k2_plugin_per_domain.csv") if x["arm"] == "M+K2" and x["score"] == "energy"}
    dv = max(abs(r["M+K2|h"] - ref[(r["method"], r["tier"], PSTREAM[r["stream"]], f"{r['domain_index']:02d}_{r['domain']}")]) for r in qrow)
    dec = json.loads((X.MIR / "10_k2_plugin/DECISION.json").read_text())
    res["G-plug"] = {"max_abs_diff_M+K2_vs_PART10": dv, "pass": dv <= 1e-6, "G-head/G-lin valid (PART 10 DECISION.json)": dec["valid"],
                     "methods_used": [m for m in PMETH if m in dec["valid"]]}
    if not res["G-plug"]["pass"]:
        dump("T1_rules.json", res); fail("G-plug")
    for r in qrow:
        for m in ("acc", "auroc", "h"):
            r[f"d{m}"] = r[f"est|{m}"] - r[f"M+K2|{m}"]
    X.wcsv(OUT / "T1_plugin_per_domain.csv", P.rnd(qrow))
    for m in PMETH:
        for bn, seeds in (("imagenet_c", (1, 2, 3)), ("laion_c", (1,))):
            for g, sts in P.groups(bn).items():
                if g == "places365_dev":
                    continue
                q = P.sel([r for r in qrow if r["method"] == m and r["benchmark"] == bn and r["seed"] in seeds], sts)
                if q:
                    out.append({"system": f"plug-in {m}", "variant": tq, "benchmark": bn, "group": g, "baseline": "M+K2",
                                **{f"base_{x}": float(np.mean(list(P.unit_means(q, f"M+K2|{x}").values()))) for x in ("acc", "auroc", "h")},
                                **{f"{x}_{k}": v for x in ("dacc", "dauroc", "dh") for k, v in P.summarise(q, x, g).items() if k in ("mean", "ci_lo", "ci_hi", "wins", "n_units", "sign_pos", "sign_n", "sign_p")}})
    X.wcsv(OUT / "T1_transfer.csv", P.rnd(out))
    res["Q8"] = {f"{o['system']}|{o['benchmark']}|{o['group']}": {"dh": o["dh_mean"], "ci": [o.get("dh_ci_lo"), o.get("dh_ci_hi")], "wins": o["dh_wins"], "n": o["dh_n_units"]} for o in out if o["group"] in ("all", "far")}
    dump("T1_rules.json", res)
    return {k: v for k, v in res.items() if k.startswith("G-")}


# ---------------------------------------------------------------- Holm and status
def summary():
    J = lambda n: json.loads((OUT / n).read_text()); m1, n1_, h1_, s1_, g1_ = J("M1_rules.json"), J("N1_rules.json"), J("H1_rules.json"), J("S1_rules.json"), J("G1_rules.json")
    T = {"Q1|imagenet_c": m1["imagenet_c"]["Q1"], "Q1|laion_c": m1["laion_c"]["Q1"], "Q4|laion_c_i1": h1_["Q4"],
         "Q5|imagenet_c": {"p": n1_["imagenet_c"]["Q5"]["p"], "ci_pass": n1_["imagenet_c"]["Q5"]["ci_pass"]}, "Q5|laion_c": {"p": n1_["laion_c"]["Q5"]["p"], "ci_pass": n1_["laion_c"]["Q5"]["ci_pass"]}}
    h = X.holm({k: v["p"] for k, v in T.items()}); st = {}
    for k, v in T.items():
        ok = v["ci_pass"] and h[k][1] and v.get("wins_pass", True)
        st[k] = {"p": v["p"], "p_holm": h[k][0], "holm_reject": bool(h[k][1]), "ci_pass": v["ci_pass"], **({"wins_pass": v["wins_pass"]} if "wins_pass" in v else {}), "status": "PASS" if ok else "FAIL"}
    st["Q2"] = {bn: m1[bn]["Q2"] for bn in BN}; st["Q2"]["status"] = "PASS" if all(m1[bn]["Q2"]["pass"] for bn in BN) else "FAIL"
    st["Q3"] = {"closed": s1_["closed"]["mean_5_datasets_dacc"], "r0.10": s1_["ratio"]["r0.10_seed1_5conf_dh"], "status": "PASS" if s1_["Q3"]["pass"] else "FAIL"}
    st["Q6"] = {**{bn: g1_[bn] for bn in BN}, "status": "PASS" if g1_["Q6"]["pass"] else "FAIL"}
    st["method_admissible"] = st["Q1|imagenet_c"]["status"] == "PASS" and st["Q1|laion_c"]["status"] == "PASS" and st["Q3"]["status"] == "PASS"
    dump("Q_STATUS.json", st)
    return st


# ---------------------------------------------------------------- self test
def selftest():
    rng = np.random.default_rng(0); n = 64 * 5; y = np.where(rng.random(n) < 0.5, rng.integers(0, C, n), -1)
    f = MU + rng.standard_normal((n, W.shape[1])) * SD * 1.3 + 0.3 * (y < 0)[:, None] * SD; us = (rng.random(n) < 0.6) & (y >= 0) | (rng.random(n) < 0.1)
    us[64:128] = False; us[64:70] = True  # a batch with 6 routed samples: E-lam R falls back
    for pops, msk in ((["P1"], None), (["P2"], us), (["P7"], y < 0)):  # Ema nmin 2 == K2X
        S = new_states(pops); V, _ = calibrate(S, pops, f, y, us, None)
        ref = X.to_logit(X.K2X()(f, None if msk is None else [msk[i:i + 64] for i in range(0, n, 64)], None if msk is None else [msk[i:i + 64] for i in range(0, n, 64)]))
        assert np.abs(V[pops[0]] - ref).max() < 1e-12, pops
    en = rng.standard_normal(n); S = new_states(["rej", "lam0", "lam0.25", "top25"]); V, dg = calibrate(S, ["rej", "lam0", "lam0.25", "top25"], f, y, us, en)
    assert np.array_equal(V["rej"], V["lam0"]), "lam0 != rej"
    assert dg["top25"]["size"] == 16 and dg["top25"]["skip"] == 0
    m = topq_mask(en[:64], 25); assert m.sum() == 16 and en[:64][m].max() <= en[:64][~m].min()
    # E-lam by hand, batch 2 (R has 6 < 8 -> R keeps batch-1 state)
    lam = Lam(0.25); x1, x2 = f[:64], f[64:128]
    lam.step(x1, us[:64]); mr, sr = x1[us[:64]].mean(0), x1[us[:64]].std(0) + EPS; mu_ = 0.9 * x1[~us[:64]].mean(0) + 0.1 * x2[~us[64:128]].mean(0)
    su = 0.9 * (x1[~us[:64]].std(0) + EPS) + 0.1 * (x2[~us[64:128]].std(0) + EPS); m2, s2 = lam.step(x2, us[64:128])
    assert np.allclose(m2, 0.25 * mr + 0.75 * mu_) and np.allclose(s2, np.sqrt(0.25 * sr ** 2 + 0.75 * su ** 2 + 0.1875 * (mr - mu_) ** 2)) and lam.R.skip == 1
    S = new_states(["P1", "top25"]); V, _ = calibrate(S, ["P1", "top25"], f, y, us, en); r = dom_metrics(V, y)
    assert abs(r["top25|D_h"] - float(P.harm(r["P1|acc"], r["top25|auroc"]))) < 1e-12
    print("selftest PASS")


def main():
    global OUT, CK, ROOT
    ap = argparse.ArgumentParser(); ap.add_argument("stage", nargs="?"); ap.add_argument("--selftest", action="store_true"); ap.add_argument("--out")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    if a.out:
        OUT = Path(a.out); ROOT = OUT / "local"; CK = ROOT / "ckpt"
    OUT.mkdir(parents=True, exist_ok=True); t, l0 = time.time(), os.getloadavg()[0]; c = os.times()
    r = {"g1": g1, "n1": n1, "m1dev": m1dev, "m1test": m1test, "s1": s1, "h1": h1, "t1": t1, "summary": summary}[a.stage](); e = os.times()
    print(json.dumps(r, indent=1, default=P.jd))
    with open(OUT / "RUNLOG.tsv", "a") as f:
        f.write("\t".join(map(str, (time.strftime("%F %T"), a.stage, X.git_head(), f"wall_s={time.time() - t:.0f}", f"cpu_s={e.user + e.system - c.user - c.system:.0f}",
                                    f"load_before={l0:.1f}", f"load_after={os.getloadavg()[0]:.1f}"))) + "\n")


if __name__ == "__main__":
    sys.exit(main())
