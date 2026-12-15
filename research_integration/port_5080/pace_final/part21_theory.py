"""PART 21 v2 (PREREG_PART21.md): causal test of the calibration-population mechanism. CPU replay of stored PO_LR logits (F), DINOv2 off.

CO (centering only): x~ = x - m + mu_S, a constant logit shift per batch. AF (affine, as K2): mu and sigma of the reference population.
Label-based populations, Delta and delta are ORACLE diagnostics. Nothing here feeds back into any method or PART 20 result.
One process, no pool. Every stream-seed unit is a checkpoint under $VRDD_5080_ROOT/PART21/ckpt/<stage>/ (resume-safe).
  python -B -m research_integration.port_5080.pace_final.part21_theory --selftest
  python -B -m research_integration.port_5080.pace_final.part21_theory <s0|c1|...|c9> [--units bn:st:sd,...] [--out DIR]
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, rankdata, spearmanr

from research_integration.port_5080 import tables_part2 as T2
from research_integration.port_5080.pace_final import part20_k2x as X
from research_integration.port_5080.pace_final import posthoc as PH
from research_integration.port_5080.pace_final.part20_x1 import population

ROOT = Path(os.environ.get("VRDD_5080_ROOT", "")) / "PART21"
OUT = X.MIR / "21_theory"
CK = ROOT / "ckpt"
W, B, MU, SD = X.W, X.B, X.MU_SRC, X.SD_SRC
JW = W - W.mean(0)
C = W.shape[0]
EPS, RHO, N = 1e-6, 0.9, 24
BN = ("imagenet_c", "laion_c")
UNITS = [(bn, st, sd) for bn in BN for st in X.ST for sd in (1, 2, 3)]
WS = (0.0, 0.25, 0.5, 0.75, 1.0)
KW = {0.0: 24, 0.25: 18, 0.5: 12, 0.75: 6, 1.0: 0}
AS = (0.25, 0.5, 1.0)
REFS = [f"w{w:g}" for w in WS] + ["P1_24", "P2_24", "P1", "P2"]
NR = 20
LABEL = {"imagenet_c": "ImageNet-C", "laion_c": "LAION-C"}


# ---------------------------------------------------------------- numerics
def jn(v):
    """|JWv| for rows v."""
    return np.linalg.norm(v @ JW.T, axis=-1)


def auc_cols(S, kn):
    """AUROC (known = positive, ties 1/2) of every column of S, in %."""
    S = S[:, None] if S.ndim == 1 else S
    r = rankdata(S, axis=0)
    nk, nu = int(kn.sum()), int((~kn).sum())
    return 100 * (r[kn].sum(0) - nk * (nk + 1) / 2) / (nk * nu)


def harm(a, u):
    a, u = np.asarray(a, float), np.asarray(u, float)
    return np.where(a + u > 0, 2 * a * u / np.maximum(a + u, 1e-300), 0.0)


def metrics(S, ok, kn):
    """S (n, A), ok (n, A) correct top-1 -> dict of arrays (A,)."""
    acc, au = 100 * ok[kn].mean(0), auc_cols(S, kn)
    return {"acc": acc, "auroc": au, "h": harm(acc, au), "G": S[kn].mean(0) - S[~kn].mean(0), "var_k": S[kn].var(0), "var_u": S[~kn].var(0)}


class ShiftEval:
    """Scores / top-1 of z + s for many constant logit shifts s (m, C): S(z + s) = zmax + log sum exp(z - zmax) exp(s)."""

    def __init__(self, z, y):
        self.zm = z.max(1)
        self.E = np.exp(z - self.zm[:, None])
        self.z32, self.y = z.astype(np.float32), y

    def scores(self, s):
        m = s.max(1)
        return self.zm[:, None] + m[None] + np.log(self.E @ np.exp(s - m[:, None]).T)

    def correct(self, s):
        s = s.astype(np.float32); ok = np.zeros((len(self.y), len(s)), bool)
        for i in np.flatnonzero(self.y >= 0):
            ok[i] = (self.z32[i] + s).argmax(1) == self.y[i]
        return ok

    def proj(self, s, v):
        """v'p of every sample under every shift: (n, m)."""
        e = np.exp(s - s.max(1, keepdims=True))
        return (self.E @ (e * v).T) / (self.E @ e.T)


class State:
    """Reference moments. rho 0: each batch on its own (population < 2 -> whole batch). rho 0.9: part20_k2x.K2X rule."""

    def __init__(self, rho):
        self.rho, self.mu, self.sd = rho, None, None

    def __call__(self, fb, masks):
        nb = len(fb); mu = np.empty((nb, fb.shape[2])); sd = np.empty_like(mu); fall = 0
        for t in range(nb):
            x = fb[t] if masks is None else fb[t][masks[t]]
            small = len(x) < 2
            fall += small
            if small and (self.rho == 0 or self.mu is None):
                x = fb[t]; small = False
            if not small:
                m, s = x.mean(0), x.std(0) + EPS
                if self.rho == 0 or self.mu is None:
                    self.mu, self.sd = m, s
                else:
                    wn = round(1 - self.rho, 12)
                    self.mu, self.sd = self.rho * self.mu + wn * m, self.rho * self.sd + wn * s
            mu[t], sd[t] = self.mu, self.sd
        return mu, sd, fall


class Dom:
    """One domain: labels, features (nb, 64, d), reconstructed logits, leave-one-batch-out Delta and delta."""

    def __init__(self, bn, st, sd, k, loaded=None):
        d = loaded or X.load(bn, st, sd, k, ("L1",))
        self.y = d["y"]; self.kn = self.y >= 0; self.L = d["L1"]; n = len(self.y)
        assert n % 64 == 0, (bn, st, sd, k, n)
        self.nb = n // 64
        self.knb = self.kn.reshape(-1, 64); self.us = d["used1"].reshape(-1, 64)
        self.f = X.feat(self.L); self.fb = self.f.reshape(self.nb, 64, -1)
        self.z = X.to_logit(self.f); self.zb = self.z.reshape(self.nb, 64, -1)
        kf = self.knb[..., None]
        sk, su = (self.fb * kf).sum(1), (self.fb * ~kf).sum(1)
        nk, nu = self.knb.sum(1)[:, None], (~self.knb).sum(1)[:, None]
        self.mk = (sk.sum(0) - sk) / (nk.sum() - nk); self.mu = (su.sum(0) - su) / (nu.sum() - nu)
        self.D, self.dl = self.mu - self.mk, self.mk - MU

    def ev(self, t):
        return ShiftEval(self.zb[t], self.y.reshape(-1, 64)[t])

    def raw(self):
        return X.lse(self.L.astype(np.float64)), self.L.argmax(1) == self.y

    def affine(self, mu, sd):
        c = (self.fb - mu[:, None]) / sd[:, None] * SD + MU
        return X.to_logit(c.reshape(len(self.y), -1))


def halves(rng, knb):
    """random half of one batch, stratified by known/unknown."""
    h = np.zeros(len(knb), bool)
    for g in (knb, ~knb):
        i = rng.permutation(np.flatnonzero(g)); h[i[:len(i) // 2]] = True
    return h


def cross(fb, kn, h):
    """Delta of both halves of one batch."""
    return [fb[q & ~kn].mean(0) - fb[q & kn].mean(0) for q in (h, ~h)]


class Refs:
    """Reference populations of C3 (and C2 base w0); RNG streams of X1 for the five compositions."""

    def __init__(self, bn, st, sd, names=REFS):
        self.names = names
        self.rng = {n: X.unit_rng(bn, st, sd, f"n24|k{KW[float(n[1:])]}" if n[0] == "w" else f"P21|{n}") for n in names if n not in ("P1", "P2")}

    def __call__(self, d):
        out = {}
        for n in self.names:
            if n == "P1":
                out[n] = (np.ones_like(d.us), 0.0); continue
            if n == "P2":
                out[n] = (d.us, 0.0); continue
            rng, ms, fl = self.rng[n], [], []
            for t in range(d.nb):
                if n[0] == "w":
                    m, f = population(rng, d.knb[t], N, KW[float(n[1:])])
                else:
                    i = np.arange(64) if n == "P1_24" else np.flatnonzero(d.us[t])
                    f = len(i) < N; m = np.zeros(64, bool)
                    m[i if f else rng.choice(i, N, replace=False)] = True
                ms.append(m); fl.append(f)
            out[n] = (np.array(ms), float(np.mean(fl)))
        return out


# ---------------------------------------------------------------- checkpoints and tables
def ckpt(stage, u, fn):
    p = CK / stage / ("__".join(map(str, u)) + ".npz")
    if p.is_file():
        with np.load(p, allow_pickle=False) as z:
            return json.loads(str(z["rows"])), {k: z[k] for k in z.files if k != "rows"}
    t = time.time(); rows, arr = fn(u)
    p.parent.mkdir(parents=True, exist_ok=True); q = p.with_suffix(".tmp.npz")
    np.savez_compressed(q, rows=json.dumps(rows, default=jd), **arr); os.replace(q, p)
    print(f"{time.strftime('%F %T')} {stage} {' '.join(map(str, u))} {time.time() - t:.0f}s load {os.getloadavg()[0]:.1f}", flush=True)
    return rows, arr


def meta(u, di, k):
    return {"benchmark": u[0], "stream": u[1], "group": X.group(u[1]), "seed": u[2], "domain_index": di, "domain": k[3:]}


def rnd(rows):
    return [{k: (float(f"{v:.9g}") if isinstance(v, float) else v) for k, v in r.items()} for r in rows]


def groups(bn):
    c = X.CONF[bn]
    g = {"far": [s for s in c if s in X.FAR], "near": list(X.NEAR), "all": list(c)}
    if bn == "imagenet_c":
        g["places365_dev"] = ["places365"]
    return g


def unit_means(rows, m):
    """{(stream, seed): domain mean of m}."""
    U = {}
    for r in rows:
        U.setdefault((r["stream"], r["seed"]), []).append(m(r) if callable(m) else r[m])
    return {k: float(np.mean(v)) for k, v in sorted(U.items())}


def cluster(U):
    c = {}
    for (s, sd), v in U.items():
        c.setdefault(s, []).append(v)
    return c


def sign_test(rows, m):
    """domains after averaging seeds (stream x domain), two-sided exact binomial; also the count over every seed."""
    g = {}
    for r in rows:
        g.setdefault((r["stream"], r["domain"]), []).append(m(r) if callable(m) else r[m])
    v = np.array([np.mean(x) for x in g.values()]); a = np.concatenate([np.asarray(x, float) for x in g.values()])
    pos, neg = int((v > 0).sum()), int((v < 0).sum())
    return {"sign_pos": pos, "sign_n": pos + neg, "sign_p": float(binomtest(pos, pos + neg).pvalue) if pos + neg else 1.0,
            "sign_pos_allseeds": int((a > 0).sum()), "sign_n_allseeds": len(a)}


def summarise(rows, m, g):
    """far / all: cluster bootstrap; near: sign test only; places365: mean only."""
    U = unit_means(rows, m); v = np.array(list(U.values()))
    r = {"mean": float(v.mean()), "wins": int((v > 0).sum()), "n_units": len(v)}
    if g in ("far", "all"):
        b = X.boot(cluster(U)); r.update(ci_lo=b["ci_lo"], ci_hi=b["ci_hi"], p=b["p"], n_clusters=b["n_clusters"])
    if g == "near":
        r.update(sign_test(rows, m))
    return r


def sel(rows, streams, **kw):
    return [r for r in rows if r["stream"] in streams and all(r[k] == v for k, v in kw.items())]


def jd(v):
    return bool(v) if isinstance(v, np.bool_) else float(v)


def dump(name, obj):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(json.dumps(obj, indent=1, default=jd) + "\n")


def rd(p):
    with open(p) as f:
        return list(csv.DictReader(f))


def need(*gates):
    """HARD FAIL when a gate this stage depends on did not pass."""
    g = json.loads((OUT / "S0_INVENTORY.json").read_text())["gates"]
    bad = [x for x in gates if not g[x]["pass"]]
    if bad:
        raise SystemExit(f"HARD FAIL: gate {bad}")


# ---------------------------------------------------------------- S0
def s0_unit(u):
    bn, st, sd = u; rows = []
    S = {p: State(RHO) for p in ("P1", "P2", "P6", "P7")}
    P = W @ X.PINV; lev = 1 - np.diag(P)
    for di, k in enumerate(X.keys(bn)):
        d = Dom(bn, st, sd, k); L = d.L.astype(np.float64); R = d.z - L
        nl, nr = np.linalg.norm(L), np.linalg.norm(R)
        floor = math.sqrt(float(((np.spacing(np.abs(d.L)).astype(np.float64) ** 2 / 12) * lev).sum()))
        r = {**meta(u, di, k), "n": len(d.y), "n_known": int(d.kn.sum()), "known_min": int(d.knb.sum(1).min()), "known_max": int(d.knb.sum(1).max()),
             "routed_min": int(d.us.sum(1).min()), "w_r": float((~d.kn)[d.us.ravel()].mean()), "dtype": str(d.L.dtype),
             "glin_raw": nr / nl, "glin_floor": floor / nl, "glin_excess": math.sqrt(max(nr ** 2 - floor ** 2, 0)) / nl,
             "glin_max_dS": float(np.abs(X.lse(d.z) - X.lse(L)).max()), "glin_argmax_equal": float((d.z.argmax(1) == L.argmax(1)).mean())}
        for p, m in (("P1", None), ("P2", d.us), ("P6", d.knb), ("P7", ~d.knb)):
            mu, s, fb = S[p](d.fb, m); Lk = d.affine(mu, s)
            q = metrics(X.lse(Lk)[:, None], (Lk.argmax(1) == d.y)[:, None], d.kn)
            r.update({f"{p}_{a}": float(q[a][0]) for a in ("acc", "auroc", "h")}); r[f"{p}_fallback"] = fb
            if p == "P1":
                Lc = X.to_logit((d.fb - mu[:, None] + MU).reshape(len(d.y), -1))
                q = metrics(X.lse(Lc)[:, None], (Lc.argmax(1) == d.y)[:, None], d.kn)
                r.update({f"C1_{a}": float(q[a][0]) for a in ("acc", "auroc", "h")})
        rows.append(r)
    return rows, {}


def math_checks(d):
    """Lemma 1 and Proposition 1a on one domain with exact population moments (PREREG C.15); returns errors only."""
    xk, xu = d.f[d.kn], d.f[~d.kn]; D = xu.mean(0) - xk.mean(0); out = {"lemma1_mean": 0.0, "lemma1_var": 0.0, "prop1a_rel": 0.0}
    for w in (0.0, 0.3, 0.7, 1.0):
        m = (1 - w) * xk.mean(0) + w * xu.mean(0)
        v = (1 - w) * ((xk - m) ** 2).mean(0) + w * ((xu - m) ** 2).mean(0)
        vt = (1 - w) * xk.var(0) + w * xu.var(0) + w * (1 - w) * D ** 2
        out["lemma1_mean"] = max(out["lemma1_mean"], float(np.abs(m - xk.mean(0) - w * D).max()))
        out["lemma1_var"] = max(out["lemma1_var"], float(np.abs(v / vt - 1).max()))
        e = ShiftEval(d.z, d.y); h = 1e-4

        def G(q):
            s = e.scores(((MU - xk.mean(0) - q * D) @ W.T)[None])[:, 0]
            return s[d.kn].mean() - s[~d.kn].mean()
        g = e.proj(((MU - xk.mean(0) - w * D) @ W.T)[None], W @ D)[:, 0]
        ana, num = g[~d.kn].mean() - g[d.kn].mean(), (G(w + h) - G(w - h)) / (2 * h)
        out["prop1a_rel"] = max(out["prop1a_rel"], float(abs(ana - num) / max(abs(num), 1e-12)))
    return out


def e5_root(tag):
    return PH.EXP / "05_unknown_ratio" / f"work_{tag}/DOCO_SM/runs/main"


RATIO = {0.1: "r010", 0.25: "r025", 0.5: None, 0.75: "r075", 0.9: "r090"}


def closed_sets():
    """name -> (runs root, seeds/tags, keys, baseline stream dir); only files that exist are listed by s0."""
    r = Path(os.environ["VRDD_5080_ROOT"]); t = {1: "main", 2: "seed2", 3: "seed3"}
    c = {"ImageNet-C": (T2.BENCH["closed"]["runs"], t, [f"{i:02d}_{x}" for i, x in enumerate(T2.CORR_C)]),
         "ImageNet-L": (r / "work_closed_p3/imagenet_l/DOCO_SM/runs", t, [f"{i:02d}_{x}" for i, x in enumerate(T2.CORR_L)])}
    for n, s in (("ImageNet-A", "imagenet_a"), ("ImageNet-R", "imagenet_r"), ("ImageNet-Sketch", "imagenet_sketch")):
        c[n] = (r / f"work_closed_p3_resize/{s}/DOCO_SM/runs", t, [f"00_{s}"])
    return c


def s0(units):
    inv = {"prereg_commit": X.git_head() if not (OUT / "PREREG_HASH").is_file() else (OUT / "PREREG_HASH").read_text().strip(), "main": {}, "e5a_seed1": {}, "closed": {}, "missing": []}
    for bn, st, sd in units:
        b = X.BENCH[bn]; ps = [b["runs"] / b["tags"][sd] / st / "PO_LR" / k / "outputs.npz" for k in X.keys(bn)]
        miss = [str(p) for p in ps if not p.is_file()]; inv["missing"] += miss
        inv["main"][f"{bn}|{st}|{sd}"] = {"domains": len(ps) - len(miss), "expected": len(ps), "bytes": sum(p.stat().st_size for p in ps if p.is_file())}
    for r, tag in RATIO.items():
        for st in X.ST:
            root = e5_root(tag) / st if tag else T2.BENCH["imagenet_c"]["runs"] / "main" / st
            ps = [root / "PO_LR" / k / "outputs.npz" for k in X.keys("imagenet_c")]
            inv["e5a_seed1"][f"{r}|{st}"] = sum(p.is_file() for p in ps); inv["missing"] += [str(p) for p in ps if not p.is_file()]
    for n, (root, tags, ks) in closed_sets().items():
        for sd, t in tags.items():
            ps = [root / t / "places365/PO_LR" / k / "outputs.npz" for k in ks]
            inv["closed"][f"{n}|{sd}"] = f"{sum(p.is_file() for p in ps)}/{len(ps)}"; inv["missing"] += [str(p) for p in ps if not p.is_file()]
    inv["batch_index"] = "not stored; batch t = rows 64t..64t+63 of outputs.npz (stream order), the same convention as posthoc.K2G"
    inv["arrays"] = "outputs.npz: logits (float16), labels (-1 = unknown), used (PO_LR routing mask, DOCO admission)"
    rows = [r for u in units for r in ckpt("s0", u, s0_unit)[0]]
    X.wcsv(OUT / "S0_gates_per_domain.csv", rnd(rows))
    k = lambda r: (r["benchmark"], r["stream"], int(r["seed"]), int(r["domain_index"]))
    g = {}
    gl = [r["glin_raw"] for r in rows]
    g["G-lin"] = {"definition": "PREREG C.1 (float16 floor removed, raw <= 1.1e-4)", "max_excess": max(r["glin_excess"] for r in rows), "max_raw": max(gl),
                  "domains_raw_above_1e-4": int(sum(v > 1e-4 for v in gl)), "domains": len(rows), "max_abs_dS": max(r["glin_max_dS"] for r in rows),
                  "min_argmax_agreement": min(r["glin_argmax_equal"] for r in rows),
                  "pass": max(r["glin_excess"] for r in rows) <= 1e-4 and max(gl) <= 1.1e-4}
    ref = {(x["benchmark"], x["ood"], int(x["seed"]), int(x["domain_position"])): x for x in rd(X.MIR / "01_main/main_results_per_domain.csv") if x["arm"] == "M2"}
    dv = {q: max(abs(r[f"P1_{q}"] - float(ref[k(r)][q.upper()])) for r in rows) for q in ("acc", "auroc", "h")}
    g["G-parity"] = {"reference": "01_main/main_results_per_domain.csv arm M2 (F+K2)", "domains": len(rows), "max_abs_diff": dv, "pass": dv["h"] <= 1e-6}
    pj, c1 = {}, 0.0
    for u in units:
        for x in json.loads((PH.OUT / f"{u[0]}__{u[1]}__s{u[2]}.json").read_text())["rows"]:
            if (x["experiment"], x["arm"]) in {("E4", p) for p in ("P1", "P2", "P6", "P7")} | {("E11", "C1")}:
                pj[(u[0], u[1], u[2], x["domain_index"], x["arm"])] = x
    dp = {p: max(abs(r[f"{p}_{q}"] - pj[(*k(r), p)][q]) for r in rows for q in ("acc", "auroc", "h")) for p in ("P1", "P2", "P6", "P7", "C1")}
    dc = {}
    if len(units) == len(UNITS):
        for x in rd(X.MIR / "04_population/population_ablation.csv"):
            if x["arm"] in ("P1", "P2", "P6", "P7") and x["ood"] in X.ST:
                for q in ("acc", "auroc", "h"):
                    m = np.mean(list(unit_means([r for r in rows if r["benchmark"] == x["benchmark"] and r["stream"] == x["ood"]], f"{x['arm']}_{q}").values()))
                    dc[x["arm"]] = max(dc.get(x["arm"], 0), abs(m - float(x[q.upper()])))
    g["G-pop"] = {"per_domain_vs_posthoc_json": {p: dp[p] for p in ("P1", "P2", "P6", "P7")}, "stream_means_vs_population_ablation_csv": dc,
                  "pass": max(list(dc.values()) + [dp[p] for p in ("P1", "P2", "P6", "P7")]) <= 1e-6}
    g["G-C1"] = {"reference": "E11 C1 (mean-only, EMA, all samples)", "max_abs_diff": dp["C1"], "pass": dp["C1"] <= 1e-6}
    u = units[0]; e = math_checks(Dom(*u, X.keys(u[0])[0]))
    g["G-math"] = {"unit": list(u), **e, "pass": e["lemma1_var"] < 1e-8 and e["lemma1_mean"] < 1e-8 and e["prop1a_rel"] < 1e-4}
    inv["gates"] = g; dump("S0_INVENTORY.json", inv); print(json.dumps(g, indent=1, default=jd))
    if not all(x["pass"] for x in g.values()):
        raise SystemExit("HARD FAIL: " + ", ".join(n for n, x in g.items() if not x["pass"]))


# ---------------------------------------------------------------- C1
def ent_max(z):
    lp = X.logsm(z); p = np.exp(lp)
    return -(p * lp).sum(-1) / math.log(C), p.max(-1)


def c1_unit(u):
    bn, st, sd = u; rows = []; R = Refs(bn, st, sd, ["w0"])
    for di, k in enumerate(X.keys(bn)):
        d = Dom(bn, st, sd, k); mu, _, _ = State(0)(d.fb, R(d)["w0"][0])
        for nm, z in (("raw F", d.z), ("CO w0 (ORACLE)", (d.zb + ((MU - mu) @ W.T)[:, None]).reshape(len(d.y), -1))):
            e, p = ent_max(z); r = {**meta(u, di, k), "logits": nm}
            for g, m in (("known", d.kn), ("unknown", ~d.kn)):
                r.update({f"H_{g}_median": float(np.median(e[m])), f"pmax_{g}_median": float(np.median(p[m]))})
            rows.append(r)
    return rows, {}


def c1(units):
    need("G-lin"); rows = [r for u in units for r in ckpt("c1", u, c1_unit)[0]]
    e, p = ent_max((MU @ W.T + B)[None]); out = []
    e0, p0 = float(e[0]), float(p[0]); z = MU @ W.T + B
    for bn in BN:
        for g, sts in groups(bn).items():
            for nm in ("raw F", "CO w0 (ORACLE)"):
                q = sel([r for r in rows if r["benchmark"] == bn], sts, logits=nm)
                if not q:
                    continue
                m = {c: float(np.mean(list(unit_means(q, c).values()))) for c in ("H_known_median", "H_unknown_median", "pmax_known_median", "pmax_unknown_median")}
                out.append({"benchmark": bn, "group": g, "logits": nm, "H_at_mu_S": e0, "pmax_at_mu_S": p0, "pmax_uniform": 1 / C, "logit_std_at_mu_S": float(z.std()), **m,
                            "H_mu_S_minus_known": e0 - m["H_known_median"], "H_mu_S_minus_unknown": e0 - m["H_unknown_median"]})
    X.wcsv(OUT / "C1_centroid.csv", rnd(out)); X.wcsv(OUT / "C1_per_domain.csv", rnd(rows))
    return {"entropy_mu_S": e0, "pmax_mu_S": p0}


# ---------------------------------------------------------------- C2
DIRS = ("-Delta", "+Delta", "-delta", "-delta (matched)")
KIND = ("random", "data-random")


def c2_unit(u):
    bn, st, sd = u; rows, raw = [], []; R = Refs(bn, st, sd, ["w0"]); SE = {"batch": State(0), "ema": State(RHO)}
    rr, rc = X.unit_rng(bn, st, sd, "P21|C2|rand"), X.unit_rng(bn, st, sd, "P21|C2|halves")
    nf = len(DIRS) + 2 * NR
    for di, k in enumerate(X.keys(bn)):
        d = Dom(bn, st, sd, k); ms, fr = R(d)["w0"]; n = len(d.y)
        rand = rr.standard_normal((NR, W.shape[1]))
        xk = d.f[d.kn]; dat = []
        for _ in range(NR):
            q = rr.permutation(len(xk)); h = len(q) // 2; dat.append(xk[q[:h]].mean(0) - xk[q[h:2 * h]].mean(0))
        dat = np.array(dat); nD, jD = np.linalg.norm(d.D, axis=1), jn(d.D)
        ndl, jdl = np.linalg.norm(d.dl, axis=1), jn(d.dl); jr, jdat = jn(rand), jn(dat)
        hv = [halves(rc, d.knb[t]) for t in range(d.nb)]
        mom = {m: SE[m](d.fb, ms) for m in SE}
        Sc = {m: np.empty((n, 1 + len(AS) * nf)) for m in SE}; Ok = {m: np.empty((n, 1 + len(AS) * nf), bool) for m in SE}
        Sf, Of = np.empty((n, 3 + NR)), np.empty((n, 3 + NR), bool)
        for t in range(d.nb):
            e = d.ev(t); i = slice(64 * t, 64 * t + 64)
            dirs = np.concatenate([[-d.D[t], d.D[t], -d.dl[t] * nD[t] / ndl[t], -d.dl[t] * jD[t] / jdl[t]],
                                   rand * (jD[t] / jr)[:, None], dat * (jD[t] / jdat)[:, None]])
            Z = dirs @ W.T
            for m in SE:
                b = (MU - mom[m][0][t]) @ W.T
                s = np.concatenate([b[None]] + [b + a * Z for a in AS])
                Sc[m][i], Ok[m][i] = e.scores(s), e.correct(s)
                if m == "batch":
                    Dh = cross(d.fb[t], d.knb[t], hv[t])
                    for q, Do in ((hv[t], Dh[1]), (~hv[t], Dh[0])):
                        s = b + np.concatenate([[np.zeros_like(Do), -Do, Do], rand * (jn(Do) / jr)[:, None]]) @ W.T
                        Sf[i][q], Of[i][q] = e.scores(s)[q], e.correct(s)[q]
        base_meta = {**meta(u, di, k), "fallback_rate": fr, "norm_Delta": float(nD.mean()), "norm_JWDelta": float(jD.mean()), "norm_delta": float(ndl.mean()),
                     "norm_JWdelta": float(jdl.mean()), "norm_random": float((jD[:, None] / jr * np.linalg.norm(rand, axis=1)).mean())}
        for m in ("batch", "ema", "batch-crossfit"):
            cf = m == "batch-crossfit"; q = metrics(Sf, Of, d.kn) if cf else metrics(Sc[m], Ok[m], d.kn)
            b = {c: float(q[c][0]) for c in ("acc", "auroc", "h", "G")}
            rows.append({**base_meta, "moments": m, "direction": "base", "a": 0.0, **b, **{f"d{c}": 0.0 for c in b}})
            for ia, a in enumerate((1.0,) if cf else AS):
                o = 1 + ia * nf; nd = 2 if cf else len(DIRS)
                for j in range(nd):
                    rows.append({**base_meta, "moments": m, "direction": DIRS[j], "a": a, **{c: float(q[c][o + j]) for c in b}, **{f"d{c}": float(q[c][o + j]) - b[c] for c in b}})
                for ki, kd in enumerate(KIND[:1] if cf else KIND):
                    c0 = o + nd + ki * NR; rr_ = {"moments": m, "direction": kd, "a": a}
                    for c in b:
                        v = q[c][c0:c0 + NR]; dv = v - b[c]
                        rr_.update({c: float(np.median(v)), f"d{c}": float(np.median(dv))})
                        raw.append(dv)
                        if c == "auroc":
                            rr_.update(dauroc_min=float(dv.min()), dauroc_q25=float(np.percentile(dv, 25)), dauroc_q75=float(np.percentile(dv, 75)), dauroc_max=float(dv.max()),
                                       beaten_by_minus_Delta=float((dv < float(q[c][o]) - b[c]).mean()))
                    rows.append({**base_meta, **rr_})
    return rows, {"random_delta": np.array(raw)}  # order: domain, moments, a, kind, (acc, auroc, h, G) x 20


def paired(rows, kd="random"):
    """per domain D rows: dAUROC(-Delta, a=1) - median_20 dAUROC(random, a=1)."""
    k = lambda r: (r["benchmark"], r["stream"], r["seed"], r["domain_index"], r["moments"])
    a = {k(r): r for r in rows if r["direction"] == "-Delta" and r["a"] == 1.0}
    return [{**{c: r[c] for c in ("benchmark", "stream", "group", "seed", "domain", "domain_index", "moments")}, "D": a[k(r)]["dauroc"] - r["dauroc"], "beaten": r["beaten_by_minus_Delta"]}
            for r in rows if r["direction"] == kd and r["a"] == 1.0]


def c2(units):
    need("G-lin"); rows = [r for u in units for r in ckpt("c2", u, c2_unit)[0]]
    X.wcsv(OUT / "C2_intervention.csv", rnd(rows)); summ, res = [], {}
    DR, DD = paired(rows), paired(rows, "data-random")
    for bn in BN:
        rb = [r for r in rows if r["benchmark"] == bn]
        if not rb:
            continue
        for g, sts in groups(bn).items():
            for m in ("batch", "ema", "batch-crossfit"):
                rm = sel(rb, sts, moments=m)
                if not rm:
                    continue
                for dr in DIRS + KIND:
                    for a in AS:
                        q = [r for r in rm if r["direction"] == dr and r["a"] == a]
                        for c in ("dauroc", "dacc", "dh", "dG") if q else ():
                            summ.append({"benchmark": bn, "group": g, "moments": m, "direction": dr, "a": a, "metric": c, **summarise(q, c, g)})
                for nm, dd in (("D", DR), ("D vs data-random", DD)):
                    q = sel([r for r in dd if r["benchmark"] == bn], sts, moments=m)
                    if q:
                        summ.append({"benchmark": bn, "group": g, "moments": m, "direction": nm, "a": 1.0, "metric": "dauroc", **summarise(q, "D", g),
                                     "random_beaten": float(np.mean([r["beaten"] for r in q]))})
        f = lambda dr, g, m="batch": next((s for s in summ if (s["benchmark"], s["group"], s["moments"], s["direction"], s["a"], s["metric"]) == (bn, g, m, dr, 1.0, "dauroc")), None)
        res[bn] = {"R1": f("D", "far"), "R2": f("+Delta", "far"), "R6_near_D": f("D", "near"), "D_ema": f("D", "far", "ema"), "D_crossfit": f("D", "far", "batch-crossfit"),
                   "D_vs_data_random": f("D vs data-random", "far")}
        if res[bn]["R1"]:
            res[bn]["R1"]["ci_pass"] = res[bn]["R1"]["ci_lo"] > 0; res[bn]["R2"]["ci_pass"] = res[bn]["R2"]["ci_hi"] < 0
    X.wcsv(OUT / "C2_summary.csv", rnd(summ)); dump("C2_rules.json", res); fig2(summ)
    return res


INK, MUT, GRID = "#191919", "#666666", "#e6e6e6"
COL = {"-Delta": "#257de0", "+Delta": "#f47230", "-delta": "#00b894", "random": "#8a8a8a", "CO": "#257de0", "AF": "#f47230"}


def plt_():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.size": 8, "axes.edgecolor": MUT, "axes.linewidth": 0.6, "axes.labelcolor": INK, "text.color": INK,
                         "xtick.color": MUT, "ytick.color": MUT, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.grid.axis": "y",
                         "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True})
    return plt


def fig2(summ):
    plt = plt_(); fig, ax = plt.subplots(2, 2, figsize=(7, 4.8), sharex=True)
    T = {"-Delta": "−Δ (away from unknown)", "+Delta": "+Δ", "-delta": "−δ", "random": "random, same ‖JWd‖ (median of 20)"}; mk = {"-Delta": "o", "+Delta": "s", "-delta": "^", "random": "D"}
    for i, bn in enumerate(BN):
        for j, g in enumerate(("far", "near")):
            x = ax[i, j]
            for dr in T:
                s = sorted([r for r in summ if (r["benchmark"], r["group"], r["moments"], r["direction"], r["metric"]) == (bn, g, "batch", dr, "dauroc")], key=lambda r: r["a"])
                if not s:
                    continue
                a = [0] + [r["a"] for r in s]
                x.plot(a, [0] + [r["mean"] for r in s], marker=mk[dr], ms=5, lw=1.6, color=COL[dr], label=T[dr], mec="white", mew=0.6)
                if g == "far":
                    x.fill_between(a, [0] + [r["ci_lo"] for r in s], [0] + [r["ci_hi"] for r in s], color=COL[dr], alpha=0.13, lw=0)
            x.axhline(0, color=MUT, lw=0.6); x.set_xticks([0, 0.25, 0.5, 1]); x.set_title(f"{LABEL[bn]}, {g}-OOD" + ("" if g == "far" else " (2 streams, no CI)"), fontsize=8.5)
            if i == 1:
                x.set_xlabel("shift length a (units of ‖Δ‖)")
            if j == 0:
                x.set_ylabel("ΔAUROC vs CO, w = 0 (pp)")
    h, l = ax[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, frameon=False, fontsize=8); fig.tight_layout(rect=(0, 0.05, 1, 1))
    for e in ("png", "pdf"):
        fig.savefig(OUT / f"F21_2_direction.{e}", dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------- C3 (also the per-batch store of C4 / C6 / C7)
def c3_unit(u):
    bn, st, sd = u; rows = []; R = Refs(bn, st, sd); SE = {(m, n): State(r) for m, r in (("batch", 0), ("ema", RHO)) for n in REFS}
    rh = X.unit_rng(bn, st, sd, "P21|C4|halves"); BT = []
    for di, k in enumerate(X.keys(bn)):
        d = Dom(bn, st, sd, k); n = len(d.y); refs = R(d); WD = d.D @ W.T; JD, Jd = d.D @ JW.T, d.dl @ JW.T; I = (JD * Jd).sum(1)
        com = {**meta(u, di, k), "pi_u": float((~d.kn).mean()), "w_r": float((~d.kn)[d.us.ravel()].mean())}
        S0, ok = d.raw(); q = metrics(S0[:, None], ok[:, None], d.kn)
        rows.append({**com, "moments": "none", "transform": "raw", "ref": "raw", **{c: float(v[0]) for c, v in q.items()}, "I": float(I.mean())})
        for m in ("batch", "ema"):
            mom = {r: SE[(m, r)](d.fb, refs[r][0]) for r in REFS}
            S, Ok, Pj = np.empty((n, len(REFS))), np.empty((n, len(REFS)), bool), np.empty((n, len(REFS)))
            for t in range(d.nb):
                e, i = d.ev(t), slice(64 * t, 64 * t + 64); s = (MU - np.array([mom[r][0][t] for r in REFS])) @ W.T
                S[i], Ok[i], Pj[i] = e.scores(s), e.correct(s), e.proj(s, WD[t])
            A, AOk = np.empty_like(S), np.empty_like(Ok)
            for j, r in enumerate(REFS):
                L = d.affine(*mom[r][:2]); A[:, j], AOk[:, j] = X.lse(L), L.argmax(1) == d.y
            for tr, s_, o_ in (("CO", S, Ok), ("AF", A, AOk)):
                q = metrics(s_, o_, d.kn)
                for j, r in enumerate(REFS):
                    mk = refs[r][0]; x = {**com, "moments": m, "transform": tr, "ref": r, **{c: float(v[j]) for c, v in q.items()}, "n_ref": float(mk.sum(1).mean()),
                                          "unknown_share": float((~d.knb)[mk].mean()), "fallback_rate": refs[r][1], "moment_fallback_batches": mom[r][2]}
                    if tr == "CO":
                        eu, ek = float(Pj[~d.kn, j].mean()), float(Pj[d.kn, j].mean()); x.update(term_u=eu, term_k=ek, dGdw=eu - ek)
                    rows.append(x)
            if m == "batch":
                for t in range(d.nb):
                    i = slice(64 * t, 64 * t + 64); kt = d.knb[t]; h = cross(d.fb[t], kt, halves(rh, kt)); sb = np.c_[S0[i], S[i][:, :len(WS)]]
                    jh = [v @ JW.T for v in h]; wh = [v @ W.T for v in h]
                    BT.append([di, t, (d.D[t] ** 2).sum(), (WD[t] ** 2).sum(), (JD[t] ** 2).sum(), h[0] @ h[1], wh[0] @ wh[1], jh[0] @ jh[1], I[t], *auc_cols(sb, kt),
                               *(sb[kt].mean(0) - sb[~kt].mean(0))])
    return rows, {"batch": np.array(BT)}


BCOL = ["domain_index", "t", "D2", "WD2", "JWD2", "D2_cf", "WD2_cf", "JWD2_cf", "I"] + [f"auroc_{x}" for x in ("raw", *REFS[:5])] + [f"G_{x}" for x in ("raw", *REFS[:5])]


def c3_rows(units):
    return [r for u in units for r in ckpt("c3", u, c3_unit)[0]]


def piv(rows, **kw):
    """{(benchmark, stream, seed, domain_index): {ref: row}} for one transform / moments."""
    P = {}
    for r in rows:
        if all(r[k] == v for k, v in kw.items()):
            P.setdefault((r["benchmark"], r["stream"], r["seed"], r["domain_index"]), {})[r["ref"]] = r
    return P


def diff_rows(P, a, b, cols=("acc", "auroc", "h", "G")):
    return [{**{c: v[a][c] for c in ("benchmark", "stream", "group", "seed", "domain", "domain_index")}, **{f"d{c}": v[a][c] - v[b][c] for c in cols}} for v in P.values()]


def c3(units):
    need("G-lin", "G-pop", "G-C1"); rows = c3_rows(units); X.wcsv(OUT / "C3_composition.csv", rnd(rows)); res, summ = {}, []
    ref = {(r["benchmark"], r["stream"], int(r["seed"]), int(r["domain_index"]), int(r["k"])): r for r in rd(X.MIR / "20_part20/X1_lambda_sweep_per_domain.csv")
           if r["variant"] == "V-aff" and r["n"] == "24"}
    dv = [abs(r[c] - float(ref[(r["benchmark"], r["stream"], r["seed"], r["domain_index"], KW[float(r["ref"][1:])])][c])) for r in rows
          if r["transform"] == "AF" and r["moments"] == "ema" and r["ref"][0] == "w" for c in ("acc", "auroc", "h")]
    res["G-X1"] = {"values": len(dv), "max_abs_diff": max(dv), "pass": max(dv) <= 1e-6}
    if not res["G-X1"]["pass"]:
        dump("C3_rules.json", res); raise SystemExit("HARD FAIL: G-X1")
    for bn in BN:
        rb = [r for r in rows if r["benchmark"] == bn]
        if not rb:
            continue
        res[bn] = {}
        for tr in ("CO", "AF"):
            for m in ("batch", "ema"):
                P = piv(rb, transform=tr, moments=m)
                for g, sts in groups(bn).items():
                    q = sel(rb, sts, transform=tr, moments=m)
                    if not q:
                        continue
                    for r in REFS:
                        x = [z for z in q if z["ref"] == r]; rec = {"kind": "level", "benchmark": bn, "transform": tr, "moments": m, "group": g, "ref": r}
                        for c in ("acc", "auroc", "h", "G", "term_u", "term_k", "dGdw", "unknown_share", "n_ref", "fallback_rate"):
                            if c in x[0]:
                                rec[c] = float(np.mean(list(unit_means(x, c).values())))
                                if c in ("acc", "auroc", "h") and g in ("far", "all"):
                                    b = X.boot(cluster(unit_means(x, c))); rec[f"{c}_lo"], rec[f"{c}_hi"] = b["ci_lo"], b["ci_hi"]
                        summ.append(rec)
                    for a, b in (("w1", "w0"), ("P1_24", "P2_24"), ("P1", "P2"), ("P1_24", "P1"), ("P2_24", "P2"), ("P1", "w0"), ("w0.5", "w0")):
                        dd = sel(diff_rows(P, a, b), sts)
                        for c in ("dacc", "dauroc", "dh", "dG"):
                            summ.append({"kind": "contrast", "benchmark": bn, "transform": tr, "moments": m, "group": g, "ref": f"{a} - {b}", "metric": c, **summarise(dd, c, g)})
                    # w* on the composition grid
                    U = {r: unit_means([z for z in q if z["ref"] == r], "h") for r in REFS[:5]}
                    ws = {k: WS[int(np.argmax([U[r][k] for r in REFS[:5]]))] for k in U["w0"]}; b = X.boot(cluster(ws)) if g in ("far", "all") else {"ci_lo": None, "ci_hi": None}
                    x0 = [z for z in q if z["ref"] == "w0"]
                    summ.append({"kind": "wstar", "benchmark": bn, "transform": tr, "moments": m, "group": g, "ref": "argmax H", "mean": float(np.mean(list(ws.values()))), "ci_lo": b["ci_lo"],
                                 "ci_hi": b["ci_hi"], "pi_u": float(np.mean([z["pi_u"] for z in x0])), "w_r": float(np.mean([z["w_r"] for z in x0])),
                                 "counts": " ".join(f"{w:g}:{list(ws.values()).count(w)}" for w in WS)})
        f = lambda **k: next((s for s in summ if s["benchmark"] == bn and all(s.get(a) == b for a, b in k.items())), None)
        base = dict(kind="contrast", moments="batch")
        r3 = f(**base, transform="CO", group="far", ref="w1 - w0", metric="dauroc")
        r3a = f(**base, transform="CO", group="all", ref="w1 - w0", metric="dauroc")
        for x in (r3, r3a):
            if x:
                x["ci_pass"] = x["ci_lo"] > 0
        res[bn]["R3"] = r3; res[bn]["R3_all_streams"] = r3a; res[bn]["R6_near_R3"] = f(**base, transform="CO", group="near", ref="w1 - w0", metric="dauroc")
        r4 = {}
        for tr in ("CO", "AF"):
            P = piv(rb, transform=tr, moments="batch")
            for g in ("far", "near", "all"):
                a, b = (f(**base, transform=tr, group=g, ref=x, metric="dauroc") for x in ("P1_24 - P2_24", "P1 - P2"))
                if a:
                    ua, ub = (unit_means(sel(diff_rows(P, *x), groups(bn)[g]), "dauroc") for x in (("P1_24", "P2_24"), ("P1", "P2")))
                    r4[f"{tr}|{g}"] = {"size_matched": a["mean"], "native": b["mean"], "same_sign": a["mean"] * b["mean"] > 0, "units_same_sign": float(np.mean([ua[k] * ub[k] > 0 for k in ua]))}
        res[bn]["R4"] = r4
        res[bn]["R9"] = {f"{tr}|{g}": {"dacc_w1_w0": f(**base, transform=tr, group=g, ref="w1 - w0", metric="dacc"), "wstar": f(kind="wstar", transform=tr, moments="batch", group=g)}
                         for tr in ("CO", "AF") for g in ("all", "far", "near")}
    X.wcsv(OUT / "C3_summary.csv", rnd(summ)); dump("C3_rules.json", res); fig3(summ); holm()
    return res


def holm():
    """Holm over R1-R3 (six tests); needs C2 and C3. R3 = far-OOD (PREREG A21-1); all confirmatory streams shown in C3_rules."""
    a, b = (json.loads((OUT / f"{c}_rules.json").read_text()) for c in ("C2", "C3")); T = {}
    for bn in BN:
        if bn in a and a[bn].get("R1") and b.get(bn, {}).get("R3"):
            T.update({f"R1|{bn}": a[bn]["R1"], f"R2|{bn}": a[bn]["R2"], f"R3|{bn}": b[bn]["R3"]})
    if T:
        h = X.holm({k: v["p"] for k, v in T.items()})
        dump("HOLM_R1_R3.json", {k: {"estimate": T[k]["mean"], "ci": [T[k]["ci_lo"], T[k]["ci_hi"]], "wins": T[k]["wins"], "n_units": T[k]["n_units"], "p": T[k]["p"], "p_holm": h[k][0],
                                     "ci_pass": T[k]["ci_pass"], "holm_reject": bool(h[k][1]), "status": "PASS" if T[k]["ci_pass"] and h[k][1] else "FAIL"} for k in T})


def fig3(summ):
    plt = plt_(); fig, ax = plt.subplots(3, 4, figsize=(7.2, 5.6), sharex=True); cols = [(bn, g) for bn in BN for g in ("far", "near")]
    for j, (bn, g) in enumerate(cols):
        for i, (c, nm) in enumerate((("acc", "ACC (%)"), ("auroc", "AUROC (%)"), ("h", "H (%)"))):
            x = ax[i, j]
            for tr, mk in (("CO", "o"), ("AF", "s")):
                v = {r["ref"]: r for r in summ if r["kind"] == "level" and (r["benchmark"], r["group"], r["transform"], r["moments"]) == (bn, g, tr, "batch")}
                if not v:
                    continue
                x.plot(WS, [v[f"w{w:g}"][c] for w in WS], marker=mk, ms=4.5, lw=1.6, color=COL[tr], mec="white", mew=0.6, label=f"{tr}, oracle mix")
                for r, m2 in (("P1_24", "*"), ("P2_24", "X")):
                    x.plot([v[r]["unknown_share"]], [v[r][c]], m2, ms=8 if m2 == "*" else 6, mfc="white", mec=COL[tr], mew=1.1, label=f"{tr}, {'all samples' if r == 'P1_24' else 'routed known'} (n = 24)")
            if i == 0:
                x.set_title(f"{LABEL[bn]}, {g}", fontsize=8.5)
            if j == 0:
                x.set_ylabel(nm)
            if i == 2:
                x.set_xlabel("unknown share w")
            x.set_xticks([0, 0.5, 1])
    h, l = ax[0, 0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=8); fig.tight_layout(rect=(0, 0.08, 1, 1))
    for e in ("png", "pdf"):
        fig.savefig(OUT / f"F21_3_tradeoff.{e}", dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------- C7
def c7(units):
    need("G-lin", "G-pop"); rows = c3_rows(units); out, res = [], {}
    for bn in BN:
        rb = [r for r in rows if r["benchmark"] == bn]
        if not rb:
            continue
        for m in ("batch", "ema"):
            co, af = piv(rb, transform="CO", moments=m), piv(rb, transform="AF", moments=m)
            dd = {r: [{**{c: v[r][c] for c in ("benchmark", "stream", "group", "seed", "domain")}, **{f"d{c}": af[k][r][c] - v[r][c] for c in ("acc", "auroc", "h", "G")},
                       "log_var_k": math.log(af[k][r]["var_k"] / v[r]["var_k"]), "log_var_u": math.log(af[k][r]["var_u"] / v[r]["var_u"])} for k, v in co.items()] for r in REFS}
            for g, sts in groups(bn).items():
                for r in REFS:
                    q = sel(dd[r], sts)
                    if not q:
                        continue
                    lv = {f"{n}_{tr}": float(np.mean([v[r][n] for k, v in pp.items() if k[1] in sts])) for tr, pp in (("CO", co), ("AF", af)) for n in ("var_k", "var_u")}
                    for c in ("dauroc", "dacc", "dh", "dG", "log_var_k", "log_var_u"):
                        out.append({"benchmark": bn, "moments": m, "group": g, "ref": r, "contrast": "AF - CO", "metric": c, **summarise(q, c, g), **(lv if c == "dauroc" else {})})
                if not sel(dd["w0"], sts):
                    continue
                for w in ("w0", "w1"):
                    q = [{**a, "v": a["dauroc"] - b["dauroc"]} for a, b in zip(dd["w0.5"], dd[w]) if a["stream"] in sts]
                    s = summarise(q, "v", g); out.append({"benchmark": bn, "moments": m, "group": g, "ref": f"w0.5 - {w}", "contrast": "(AF - CO) difference", "metric": "dauroc", **s})
                    res.setdefault(bn, {}).setdefault(m, {})[f"{g}|w0.5 - {w}"] = s
                for w in ("w0", "w1"):
                    res[bn][m][f"{g}|AF - CO at {w}"] = next(o for o in out if (o["benchmark"], o["moments"], o["group"], o["ref"], o["metric"]) == (bn, m, g, w, "dauroc"))
        r = res[bn]["batch"]
        if "far|w0.5 - w0" in r:
            res[bn]["R8"] = {"pass": r["far|w0.5 - w0"]["ci_hi"] < 0 and r["far|w0.5 - w1"]["ci_hi"] < 0, "means_agree": r["far|w0.5 - w0"]["mean"] < 0 and r["far|w0.5 - w1"]["mean"] < 0}
    X.wcsv(OUT / "C7_scale.csv", rnd(out)); dump("C7_rules.json", res)
    return {bn: res[bn].get("R8") for bn in res}


# ---------------------------------------------------------------- C4
def pcorr(x, y, z):
    """Pearson correlation of x and y after linear regression on z."""
    r = np.corrcoef([x, y, z]); d = (1 - r[0, 2] ** 2) * (1 - r[1, 2] ** 2)
    return float((r[0, 1] - r[0, 2] * r[1, 2]) / math.sqrt(d)) if d > 0 else float("nan")


def boot_stat(T, fn, B=10000, seed=0):
    """cluster bootstrap over streams of fn(stacked arrays); T {stream: (n, p) array}. Pearson-type fn get moments, so resampling is exact and cheap."""
    S = list(T); rng = np.random.default_rng(seed); idx = rng.integers(0, len(S), (B, len(S)))
    M = np.array([np.r_[len(T[s]), T[s].sum(0), (T[s].T @ T[s]).ravel()] for s in S]); p = T[S[0]].shape[1]

    def ev(m):
        n, mu = m[0], m[1:1 + p] / m[0]; c = m[1 + p:].reshape(p, p) / n - np.outer(mu, mu); s = np.sqrt(np.diag(c))
        return fn(c / np.outer(s, s))
    st = np.array([ev(M[i].sum(0)) for i in idx]); lo, hi = np.nanpercentile(st, [2.5, 97.5])
    return {"value": float(ev(M.sum(0))), "ci_lo": float(lo), "ci_hi": float(hi), "n_rows": int(M[:, 0].sum()), "n_clusters": len(S)}


def pc_mat(r):
    d = (1 - r[0, 2] ** 2) * (1 - r[1, 2] ** 2)
    return (r[0, 1] - r[0, 2] * r[1, 2]) / math.sqrt(d) if d > 0 else float("nan")


def batches(units):
    """{(bn, st, sd): {column: array}} from the C3 store."""
    return {u: dict(zip(BCOL, ckpt("c3", u, c3_unit)[1]["batch"].T)) for u in units}


def c4(units):
    need("G-lin"); BT = batches(units); out, res = [], {}
    for bn in BN:
        for g, sts in groups(bn).items():
            us = [u for u in units if u[0] == bn and u[1] in sts]
            if not us:
                continue
            for w in WS[1:]:
                for tgt in ("G", "auroc"):
                    for cf in ("", "_cf"):
                        for lev in ("batch pooled", "batch within unit", "domain means"):
                            T = {}
                            for u in us:
                                b = BT[u]; a = np.c_[b[f"{tgt}_w{w:g}"] - b[f"{tgt}_w0"], b["JWD2" + cf], b["D2" + cf], b["WD2" + cf]]
                                if lev == "domain means":
                                    a = np.array([a[b["domain_index"] == i].mean(0) for i in np.unique(b["domain_index"])])
                                if lev == "batch within unit":
                                    a = a - a.mean(0)
                                T.setdefault(u[1], []).append(a)
                            T = {s: np.concatenate(v) for s, v in T.items()}; al = np.concatenate(list(T.values())); rec = {"benchmark": bn, "group": g, "w": w, "target": f"d{tgt}", "predictor": "cross-fit" if cf else "leave-one-batch-out", "level": lev}
                            if g in ("far", "all"):
                                b = boot_stat(T, pc_mat); rec.update(partial_JWD2_given_D2=b["value"], ci_lo=b["ci_lo"], ci_hi=b["ci_hi"], n_rows=b["n_rows"], n_clusters=b["n_clusters"])
                            else:
                                rec.update(partial_JWD2_given_D2=pcorr(al[:, 0], al[:, 1], al[:, 2]), n_rows=len(al))
                            r = np.corrcoef(al.T); rec.update(r_JWD2=r[0, 1], r_D2=r[0, 2], r_WD2=r[0, 3], partial_JWD2_given_WD2=pcorr(al[:, 0], al[:, 1], al[:, 3]), r_JWD2_D2=r[1, 2])
                            if lev == "batch pooled":
                                pred = w / C * al[:, 1]; ra = al[:, 0] / pred
                                rec.update(ratio_median=float(np.median(ra)), ratio_q25=float(np.percentile(ra, 25)), ratio_q75=float(np.percentile(ra, 75)), pred_mean=float(pred.mean()), emp_mean=float(al[:, 0].mean()),
                                           sign_agreement=float((al[:, 0] * pred > 0).mean()))
                            out.append(rec)
                            if (g, w, tgt, cf, lev) == ("all", 1.0, "auroc", "", "batch pooled"):
                                res[bn] = {**rec, "ci_pass": rec["ci_lo"] > 0}
    X.wcsv(OUT / "C4_predictors.csv", rnd(out)); res["R5_pass"] = all(res[bn]["ci_pass"] for bn in BN if bn in res); dump("C4_rules.json", res)
    ROOT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(ROOT / "C4_per_batch.npz", columns=np.array(BCOL), **{"__".join(map(str, u)): np.c_[tuple(b.values())] for u, b in BT.items()})
    return res


# ---------------------------------------------------------------- C5
CL = ("CC", "WC", "CW", "WW")


def c5_unit(u):
    bn, st, sd = u; rows = []; rg = X.unit_rng(bn, st, sd, "P21|C5|pairs")
    for di, k in enumerate(X.keys(bn)):
        d = Dom(bn, st, sd, k); m1, s1, _ = State(0)(d.fb, None); m2, s2, fb = State(0)(d.fb, d.us); WD = d.D @ W.T
        zz = d.zb
        Lp = {"CO": (zz + ((MU - m1) @ W.T)[:, None], zz + ((MU - m2) @ W.T)[:, None]),
              "AF": (d.affine(m1, s1).reshape(d.nb, 64, -1), d.affine(m2, s2).reshape(d.nb, 64, -1))}
        for tr, (L1, L2) in Lp.items():
            sh = L1.shape; S1, S2 = (X.lse(v.reshape(-1, C)).reshape(sh[:2]) for v in (L1, L2)); mid = (L1 + L2) / 2; p = np.exp(X.logsm(mid.reshape(-1, C))).reshape(sh)
            qv = (p * WD[:, None]).sum(-1); rv = (p * (L1 - L2)).sum(-1)  # lse/logsm reduce axis 1: 2-D only (A21-2)
            acc = {}
            au1, au2 = [], []
            for t in range(d.nb):
                ik, iu = np.flatnonzero(d.knb[t]), np.flatnonzero(~d.knb[t]); a, b = (x.ravel() for x in np.meshgrid(ik, iu, indexing="ij"))
                if len(a) > 2000:
                    q = rg.choice(len(a), 2000, replace=False); a, b = a[q], b[q]
                g1, g2 = S1[t, a] - S1[t, b], S2[t, a] - S2[t, b]; c = np.where(g2 > 0, np.where(g1 > 0, 0, 2), np.where(g1 > 0, 1, 3))
                v, rl, dg = qv[t, b] - qv[t, a], rv[t, a] - rv[t, b], g1 - g2
                for sn, sv in (("theory", v > 0), ("realised", rl > 0)):
                    for ci, cn in enumerate(CL):
                        for si, sm in (("pos", sv), ("neg", ~sv)):
                            m = (c == ci) & sm; e = acc.setdefault((sn, cn, si), [0, 0.0, 0.0, 0.0]); e[0] += int(m.sum()); e[1] += float(dg[m].sum()); e[2] += float(np.abs(g2[m]).sum()); e[3] += float((dg[m] > 0).sum())
                e = acc.setdefault(("err", "-", "-"), [0, 0.0, 0.0, 0.0]); e[0] += len(a); e[1] += float(np.abs(dg - rl).sum()); e[2] += float(np.abs(dg).sum())
            N_ = acc[("err", "-", "-")][0]; r = {**meta(u, di, k), "transform": tr, "pairs": N_, "moment_fallback_batches": fb, "midpoint_rel_error": acc[("err", "-", "-")][1] / max(acc[("err", "-", "-")][2], 1e-12)}
            for (sn, cn, si), e in acc.items():
                if sn != "err":
                    r.update({f"{sn}_{cn}_{si}_n": e[0], f"{sn}_{cn}_{si}_dG": e[1], f"{sn}_{cn}_{si}_absmargin": e[2], f"{sn}_{cn}_{si}_up": e[3]})
            rows.append(r)
    return rows, {}


def c5(units):
    need("G-lin", "G-pop"); rows = [r for u in units for r in ckpt("c5", u, c5_unit)[0]]; X.wcsv(OUT / "C5_pairs_per_domain.csv", rnd(rows)); out = []
    for bn in BN:
        for g, sts in groups(bn).items():
            for tr in ("CO", "AF"):
                q = sel([r for r in rows if r["benchmark"] == bn], sts, transform=tr)
                if not q:
                    continue
                T = lambda n: sum(r[n] for r in q); n = T("pairs"); rec = {"benchmark": bn, "group": g, "transform": tr, "contrast": "P2 -> P1 (native size, no EMA)", "pairs": n}
                cn = {c: sum(T(f"theory_{c}_{s}_n") for s in ("pos", "neg")) for c in CL}; dG = {c: sum(T(f"theory_{c}_{s}_dG") for s in ("pos", "neg")) for c in CL}; tot = sum(dG.values())
                rec.update({f"pct_{c}": 100 * cn[c] / n for c in CL}); rec["dAUROC_within_batch"] = 100 * (cn["WC"] - cn["CW"]) / n; rec["dG"] = tot / n
                for c in CL:
                    rec[f"dG_from_{c}"] = dG[c] / n; rec[f"abs_margin_before_{c}"] = sum(T(f"theory_{c}_{s}_absmargin") for s in ("pos", "neg")) / max(cn[c], 1)
                rec["dG_from_nonflipping"] = (dG["CC"] + dG["WW"]) / n
                for sn in ("theory", "realised"):
                    for s in ("pos", "neg"):
                        rec[f"{sn}_{s}_pair_share"] = sum(T(f"{sn}_{c}_{s}_n") for c in CL) / n; rec[f"{sn}_{s}_dAUROC"] = 100 * (T(f"{sn}_WC_{s}_n") - T(f"{sn}_CW_{s}_n")) / n
                        rec[f"{sn}_{s}_dG"] = sum(T(f"{sn}_{c}_{s}_dG") for c in CL) / n
                    up = sum(T(f"{sn}_{c}_pos_up") for c in CL); dn = sum(T(f"{sn}_{c}_neg_n") - T(f"{sn}_{c}_neg_up") for c in CL); rec[f"{sn}_sign_agreement"] = (up + dn) / n
                rec["midpoint_rel_error"] = float(np.mean([r["midpoint_rel_error"] for r in q])); out.append(rec)
    X.wcsv(OUT / "C5_pairs.csv", rnd(out))
    return {}


# ---------------------------------------------------------------- C6
def c6(units):
    need("G-lin"); rows = c3_rows(units); raw = {k: v["raw"] for k, v in piv(rows, transform="raw").items()}; out, res = [], {}
    co = {m: piv(rows, transform="CO", moments=m) for m in ("batch", "ema")}
    for k, r in raw.items():
        for m in co:
            w0 = co[m][k]["w0"]; dG, dA = r["G"] - w0["G"], r["auroc"] - w0["auroc"]
            out.append({**{c: r[c] for c in ("benchmark", "stream", "group", "seed", "domain_index", "domain")}, "moments": m, "I": r["I"], "pred_dG": -r["I"] / C, "G_raw_minus_CO0": dG, "AUROC_raw_minus_CO0": dA,
                        "sign_ok_G": (-r["I"]) * dG > 0, "sign_ok_AUROC": (-r["I"]) * dA > 0})
    X.wcsv(OUT / "C6_delta.csv", rnd(out))
    for bn in BN:
        for g, sts in groups(bn).items():
            for m in co:
                q = sel([r for r in out if r["benchmark"] == bn], sts, moments=m)
                if q:
                    res[f"{bn}|{g}|{m}"] = {"domains": len(q), "sign_ok_G": float(np.mean([r["sign_ok_G"] for r in q])), "sign_ok_AUROC": float(np.mean([r["sign_ok_AUROC"] for r in q])),
                                            "share_I_negative": float(np.mean([r["I"] < 0 for r in q])), "share_dG_positive": float(np.mean([r["G_raw_minus_CO0"] > 0 for r in q])),
                                            "share_dAUROC_positive": float(np.mean([r["AUROC_raw_minus_CO0"] > 0 for r in q])), "mean_dAUROC": float(np.mean([r["AUROC_raw_minus_CO0"] for r in q])),
                                            "spearman_I_dG": float(spearmanr([-r["I"] for r in q], [r["G_raw_minus_CO0"] for r in q]).correlation),
                                            "spearman_I_dAUROC": float(spearmanr([-r["I"] for r in q], [r["AUROC_raw_minus_CO0"] for r in q]).correlation)}
    k = [f"{bn}|all|batch" for bn in BN if f"{bn}|all|batch" in res]
    res["R7"] = {"pass": all(res[x]["sign_ok_G"] >= 0.8 and res[x]["sign_ok_AUROC"] >= 0.8 for x in k), "G_only_pass": all(res[x]["sign_ok_G"] >= 0.8 for x in k),
                 "AUROC_only_pass": all(res[x]["sign_ok_AUROC"] >= 0.8 for x in k)}
    dump("C6_rules.json", res)
    return res["R7"]


# ---------------------------------------------------------------- C8
def c8(units):
    g = {}
    for x in rd(X.MIR / "05_unknown_ratio/e5a_per_domain.csv"):
        if float(x["ratio"]) > 0:
            g[(float(x["ratio"]), x["stream"], int(x["domain_index"]), x["system"])] = x
    out = []
    for r, tag in RATIO.items():
        for st in X.ST:
            for di, k in enumerate(X.keys("imagenet_c")):
                z = np.load((e5_root(tag) if tag else T2.BENCH["imagenet_c"]["runs"] / "main") / st / "PO_LR" / k / "outputs.npz")
                kn, us = z["labels"] >= 0, z["used"].astype(bool); a, b = g[(r, st, di, "F+K2 all-target")], g[(r, st, di, "F+K2 routed-known")]
                out.append({"ratio": r, "stream": st, "group": X.group(st), "domain_index": di, "domain": k[3:], "pi_u": float((~kn).mean()), "route_rate": float(us.mean()), "w_r": float((~kn[us]).mean()),
                            "recorded_precision": float(a["route_precision"]), "precision_diff": 100 * float(kn[us].mean()) - float(a["route_precision"]), "pi_u_minus_w_r": float((~kn).mean() - (~kn[us]).mean()),
                            **{f"gain_{c}": float(a[c]) - float(b[c]) for c in ("acc", "auroc", "h")}})
    agg = {}
    for o in out:
        agg.setdefault((o["ratio"], o["stream"]), []).append(o)
    num = ("pi_u", "w_r", "route_rate", "pi_u_minus_w_r", "gain_acc", "gain_auroc", "gain_h")
    A = [{"level": "stream", "ratio": r, "stream": s, "group": X.group(s), "n_domains": len(v), **{c: float(np.mean([o[c] for o in v])) for c in num}} for (r, s), v in agg.items()]
    R = [{"level": "ratio mean", "ratio": r, "stream": nm, "n_domains": 15 * len(ss), **{c: float(np.mean([o[c] for o in A if o["ratio"] == r and o["stream"] in ss])) for c in num}}
         for r in RATIO for nm, ss in (("6 streams", X.ST), ("5 confirmatory", X.ST[1:]), ("far (conf.)", [s for s in X.ST[1:] if s in X.FAR]), ("near", X.NEAR))]
    X.wcsv(OUT / "C8_router.csv", rnd(R + A)); X.wcsv(OUT / "C8_router_per_domain.csv", rnd(out)); res = {"max_abs_precision_diff_vs_recorded_pp": max(abs(o["precision_diff"]) for o in out)}
    for nm, ss in (("6 streams", X.ST), ("5 confirmatory", X.ST[1:])):
        q = [a for a in A if a["stream"] in ss]; d = [a["pi_u_minus_w_r"] for a in q]
        for c in ("gain_auroc", "gain_h", "gain_acc"):
            v = [a[c] for a in q]; s = spearmanr(d, v); rm = [x for x in R if x["stream"] == nm]
            res[f"{nm}|{c}"] = {"spearman_stream_x_ratio": float(s.correlation), "n": len(q), "spearman_ratio_means": float(spearmanr([x["pi_u_minus_w_r"] for x in rm], [x[c] for x in rm]).correlation),
                                "spearman_within_stream": {st: float(spearmanr([a["pi_u_minus_w_r"] for a in q if a["stream"] == st], [a[c] for a in q if a["stream"] == st]).correlation) for st in ss},
                                "sign_agreement": float(np.mean([x * y > 0 for x, y in zip(d, v)])), "share_predictor_positive": float(np.mean([x > 0 for x in d])), "share_gain_positive": float(np.mean([y > 0 for y in v]))}
    dump("C8_rules.json", res)
    return res


# ---------------------------------------------------------------- C9
def c9(units):
    out, blocked = [], []
    for nm, (root, tags, ks) in closed_sets().items():
        for sd, t in tags.items():
            S = {(m, p): X.K2X(rho=r) for m, r in (("ema", RHO), ("batch", 0.0)) for p in ("P1", "P2")}
            ps = [root / t / "places365/PO_LR" / k / "outputs.npz" for k in ks]
            if not all(p.is_file() for p in ps):
                blocked += [str(p) for p in ps if not p.is_file()]; continue
            for di, (k, p) in enumerate(zip(ks, ps)):
                z = np.load(p); y, us, f = z["labels"], z["used"].astype(bool), X.feat(z["logits"]); assert (y >= 0).all()
                acc = lambda L: 100 * float((L.argmax(1) == y).mean()); cut = [us[i:i + 64] for i in range(0, len(y), 64)]
                r = {"dataset": nm, "seed": sd, "domain": k[3:], "n": len(y), "F_acc": acc(z["logits"]), "false_rejection": 100 * float(1 - us.mean())}
                for (m, q), kk in S.items():
                    L = X.to_logit(kk(f, None if q == "P1" else cut, None if q == "P1" else cut)); r[f"{q}_acc_{m}"] = acc(L)
                r.update({f"P1_minus_P2_{m}": r[f"P1_acc_{m}"] - r[f"P2_acc_{m}"] for m in ("ema", "batch")}); out.append(r)
    av = []
    for nm in closed_sets():
        q = [r for r in out if r["dataset"] == nm]
        if q:
            num = [c for c in q[0] if c not in ("dataset", "seed", "domain", "n")]; sm = [{c: np.mean([r[c] for r in q if r["seed"] == s]) for c in num} for s in sorted({r["seed"] for r in q})]
            av.append({"dataset": nm, "seed": "mean", "domain": f"{len(q)} domain-seeds", "n": sum(r["n"] for r in q), **{c: float(np.mean([s[c] for s in sm])) for c in num},
                       "P1_minus_P2_ema_seed_min": float(min(s["P1_minus_P2_ema"] for s in sm)), "P1_minus_P2_ema_seed_max": float(max(s["P1_minus_P2_ema"] for s in sm))})
    X.wcsv(OUT / "C9_closed.csv", rnd(av + out)); dump("C9_rules.json", {"blocked": blocked, "means": av})
    return {"blocked": len(blocked)}


# ---------------------------------------------------------------- self test (synthetic features only) and entry point
def selftest():
    rng = np.random.default_rng(0); n = 64 * 6; y = np.where(rng.random(n) < 0.5, rng.integers(0, C, n), -1)
    f = MU + rng.standard_normal((n, W.shape[1])) * SD * 1.3 + 0.2 * (y < 0)[:, None] * rng.standard_normal(W.shape[1]); us = rng.random(n) < 0.6
    d = Dom("synthetic", "x", 0, "00_x", {"y": y, "used1": us, "L1": X.to_logit(f)}); err = math_checks(d); assert err["lemma1_var"] < 1e-8 and err["prop1a_rel"] < 1e-4, err
    for r in (0.0, RHO):  # State == K2X, shift trick == direct logits
        for m in (None, d.us):
            mu, s, _ = State(r)(d.fb, m); L = X.to_logit(X.K2X(rho=r)(d.f, None if m is None else list(m), None if m is None else list(m))); assert np.abs(d.affine(mu, s) - L).max() < 1e-8
            Lc = X.to_logit(X.K2X(rho=r, mode="mean")(d.f, None if m is None else list(m)))
            for t in range(d.nb):
                e, i = d.ev(t), slice(64 * t, 64 * t + 64); z = ((MU - mu[t]) @ W.T)[None]
                assert np.abs(e.scores(z)[:, 0] - X.lse(Lc[i])).max() < 1e-8 and (e.correct(z)[:, 0] == (Lc[i].argmax(1) == y[i])).all()
    from sklearn.metrics import roc_auc_score
    S = np.round(rng.standard_normal((n, 3)), 1); assert np.allclose(auc_cols(S, d.kn), [100 * roc_auc_score(d.kn, S[:, j]) for j in range(3)])
    t = 2; keep = np.arange(n) // 64 != t; assert np.allclose(d.mk[t], d.f[keep & d.kn].mean(0)) and np.allclose(d.mu[t], d.f[keep & ~d.kn].mean(0))
    x, yv, z = rng.standard_normal((3, 500)); yv = yv + x + z; x = x + z
    rx, ry = (v - np.polyval(np.polyfit(z, v, 1), z) for v in (x, yv)); assert abs(pcorr(x, yv, z) - np.corrcoef(rx, ry)[0, 1]) < 1e-10
    b = boot_stat({"a": np.c_[yv, x, z][:200], "b": np.c_[yv, x, z][200:]}, pc_mat, B=50); assert abs(b["value"] - pcorr(x, yv, z)) < 1e-10
    print("selftest PASS", err)


def main():
    global OUT, CK, ROOT
    ap = argparse.ArgumentParser(); ap.add_argument("stage", nargs="?"); ap.add_argument("--selftest", action="store_true"); ap.add_argument("--units"); ap.add_argument("--out")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    units = UNITS
    if a.units:
        units = [(x.split(":")[0], x.split(":")[1], int(x.split(":")[2])) for x in a.units.split(",")]; assert a.out, "--units needs --out"
    if a.out:
        OUT = Path(a.out); ROOT = OUT / "local"; CK = ROOT / "ckpt"
    OUT.mkdir(parents=True, exist_ok=True); t, l0 = time.time(), os.getloadavg()[0]; c = os.times()
    r = {"s0": s0, "c1": c1, "c2": c2, "c3": c3, "c7": c7, "c4": c4, "c5": c5, "c6": c6, "c8": c8, "c9": c9}[a.stage](units); e = os.times()
    print(json.dumps(r, indent=1, default=jd))
    with open(OUT / "RUNLOG.tsv", "a") as f:
        f.write("\t".join(map(str, (time.strftime("%F %T"), a.stage, f"units={len(units)}", X.git_head(), f"wall_s={time.time() - t:.0f}", f"cpu_s={e.user + e.system - c.user - c.system:.0f}", f"load_before={l0:.1f}",
                                    f"load_after={os.getloadavg()[0]:.1f}"))) + "\n")


if __name__ == "__main__":
    sys.exit(main())
