"""PILOT_TRIADE_FCLW (frozen, PILOT_TRIADE_FCLW.md): reliability-aware FC recolouring of TRIADE branch A. CPU, 3060 logits.
  smoke:   python -B -m research_integration.strong_method.diag.pilot_triade_fclw smoke
  worker:  python -B -m research_integration.strong_method.diag.pilot_triade_fclw job <imagenet_c|laion_c> <seed>
  report:  python -B -m research_integration.strong_method.diag.pilot_triade_fclw report > .../logs/pilot_triade_fclw.md
"""
from __future__ import annotations

import glob
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.covariance import ledoit_wolf
from sklearn.metrics import roc_auc_score

from research_integration.dual_backbone.final_system import RunningZ, hm, logsm, lse
from research_integration.strong_method.diag import final_tables_k2 as FK
from research_integration.strong_method.diag.pilot_fcr0 import feat, logit, sym_pow
from research_integration.strong_method.diag.pilot_triade_fc import DINO, LOG, RUNS, ST, TAG, TEST, TRAIN, boot_ci

NEW = ["FCLW-S", "FCLW", "FCLW-OT", "FCLW-GEO"]
ARMS = ["T", "PACE"] + NEW
OLD = ["FC-300", "FC-30k"]


def source300():
    X = np.load(TRAIN)["X"][:, -1].astype(np.float64)
    idx = np.random.default_rng(0).choice(len(X), 300, replace=False)   # same rows as FC-300
    X3 = X[idx]
    S, _ = ledoit_wolf(X3)
    return X3.mean(0), S


def oas(C, n):
    p = len(C); mu = np.trace(C) / p; a = float(np.mean(C ** 2))
    den = (n + 1) * (a - mu ** 2 / p)
    rho = 1.0 if den == 0 else min((a + mu ** 2) / den, 1.0)
    return (1 - rho) * C + rho * mu * np.eye(p), rho


class LWMaps:
    """EMA test statistics exactly as EMAFC; returns the four new feature maps for one batch stream."""

    def __init__(self, mu_s, S_s):
        self.mu_s, self.S_s, self.Hs = mu_s, S_s, sym_pow(S_s, 0.5, ridge=False)
        self.m = self.C = None; self.s1 = self.s2 = 1.0; self.rhos = []

    def __call__(self, f):
        out = {a: np.empty_like(f) for a in NEW}
        for i in range(0, len(f), 64):
            x = f[i:i + 64]
            mu = x.mean(0); xc = x - mu; Cb = xc.T @ xc / len(x)
            if self.m is None:
                self.m, self.C = mu, Cb
            else:
                self.m = 0.9 * self.m + 0.1 * mu; self.C = 0.9 * self.C + 0.1 * Cb
                self.s1 = 0.9 * self.s1 + 0.1; self.s2 = 0.81 * self.s2 + 0.01
            xm = x - self.m
            # FCLW-S: test side unchanged (as EMAFC), source Ledoit-Wolf
            Cold = 0.9 * self.C + 0.1 * np.diag(np.diag(self.C))
            out["FCLW-S"][i:i + 64] = xm @ (self.Hs @ sym_pow(Cold, -0.5)).T + self.mu_s
            # FCLW / OT / GEO: test side OAS
            St, rho = oas(self.C, 64 * self.s1 ** 2 / self.s2); self.rhos.append(rho)
            St = St + 1e-6 * np.trace(St) / len(St) * np.eye(len(St))          # ridge as sym_pow(ridge=True)
            w, V = np.linalg.eigh(St); w = np.clip(w, 1e-12, None)
            Th, Tih = (V * w ** 0.5) @ V.T, (V * w ** -0.5) @ V.T
            out["FCLW"][i:i + 64] = xm @ (self.Hs @ Tih).T + self.mu_s
            Tm = Tih @ sym_pow(Th @ self.S_s @ Th, 0.5, ridge=False) @ Tih
            fot = xm @ Tm + self.mu_s                                         # Tm symmetric
            out["FCLW-OT"][i:i + 64] = fot
            t = 1.0 - rho
            out["FCLW-GEO"][i:i + 64] = (1 - t) * x + t * fot
        return out


def old_rows(bench, seed):
    rows = json.load(open(LOG / f"pilot_triade_fc_{bench}_s{seed}.json"))["rows"]
    return {(r["stream"], r["domain"], r["arm"]): r for r in rows}


def run(bench, seed, streams, limit=None):
    mu_s, S_s = source300()
    tag = TAG[(bench, seed)]; old = old_rows(bench, seed)
    out, par, rho_all = [], 0.0, []
    t0 = time.time()
    for st in streams:
        kV, kA = FK.K2(), FK.K2()
        mp = LWMaps(mu_s, S_s)
        Z = {a: (RunningZ(), RunningZ()) for a in ARMS}
        keys = sorted(Path(p).name for p in glob.glob(str(RUNS / tag / st / "PO_LR" / "*")) if Path(p).is_dir())
        assert len(keys) == (15 if bench == "imagenet_c" else 6), (tag, st, keys)
        for k in keys[:limit]:
            zV = np.load(RUNS / tag / st / "PO_LR" / k / "outputs.npz")
            zA = np.load(RUNS / tag / st / "PO_LR_ALL" / k / "outputs.npz")
            y = zV["labels"]; assert np.array_equal(zA["labels"], y)
            dz = np.load(DINO / bench / st / f"{k}.npz")
            Ld = dz["logits"]; assert len(Ld) == len(y)
            if "labels" in dz.files:
                assert np.array_equal(dz["labels"], y)
            kn = y >= 0
            LV = kV(zV["logits"])
            pred = ((logsm(LV) + logsm(Ld)) / 2).argmax(1)
            acc = float((pred[kn] == y[kn]).mean())
            ed = lse(Ld)
            fA = feat(kA(zA["logits"]))
            maps = mp(fA)
            for a in ARMS:
                s = lse(logit(fA)) if a == "T" else lse(LV) if a == "PACE" else lse(logit(maps[a]))
                auc = float(roc_auc_score(kn, Z[a][0](s) + Z[a][1](ed)))
                r = dict(bench=bench, seed=seed, stream=st, domain=k, arm=a, acc=100 * acc, auroc=100 * auc, h=100 * hm(acc, auc))
                out.append(r)
                if a in ("T", "PACE"):
                    o = old[(st, k, a)]
                    par = max(par, *(abs(r[m] - o[m]) for m in ("acc", "auroc", "h")))
            for a in OLD:
                o = dict(old[(st, k, a)]); out.append(o)
            print(f"{bench} s{seed} {st} {k} {time.time() - t0:.0f}s", file=sys.stderr, flush=True)
        rho_all += mp.rhos
    return out, par, float(np.mean(rho_all)), time.time() - t0


def job(bench, seed):
    out, par, rho, rt = run(bench, seed, ST)
    json.dump(dict(rows=out, parity_max_abs=par, mean_rho_test=rho, runtime_s=rt),
              open(LOG / f"pilot_triade_fclw_{bench}_s{seed}.json", "w"))
    print(f"done {bench} s{seed}: Q1 parity max |diff| {par:.1e} ({'PASS' if par <= 1e-9 else 'FAIL'}), {rt / 60:.1f} min",
          file=sys.stderr)


def smoke():
    out, par, rho, rt = run("imagenet_c", 1, ["places365"], limit=2)
    print(f"SMOKE imagenet_c s1 places365 2 domains: Q1 parity T/PACE max |diff| {par:.1e} -> "
          f"{'PASS' if par <= 1e-9 else 'FAIL'}; {rt:.0f}s ({rt / 2:.0f}s per domain). No FCLW number printed.")


def report():
    import pandas as pd
    rows, meta = [], {}
    for f in sorted(LOG.glob("pilot_triade_fclw_*_s*.json")):
        j = json.load(open(f)); rows += j["rows"]; meta[f.stem] = j
    d = pd.DataFrame(rows)
    w = d.pivot_table(index=["bench", "seed", "stream", "domain"], columns="arm", values=["acc", "auroc", "h"])
    P = print
    P("# PILOT_TRIADE_FCLW (frozen), RTX 3060 stored logits, CPU replay\n")
    q1 = max(m["parity_max_abs"] for m in meta.values()); accs = w["acc"]
    q2 = float((accs.max(1) - accs.min(1)).max())
    ok = len(meta) == 6 and q1 <= 1e-9 and q2 == 0
    P(f"Gates: jobs {len(meta)}/6; Q1 T/PACE vs pilot_triade_fc max |diff| {q1:.1e}; Q2 ACC spread across arms {q2:.1e}; "
      f"Q3 asserted -> {'PASS' if ok else 'FAIL'}\n")
    P("Mean OAS intensity rho_test (t = 1 - rho for FCLW-GEO): "
      + ", ".join(f"{k.replace('pilot_triade_fclw_', '')} {m['mean_rho_test']:.3f}" for k, m in meta.items()) + "\n")
    if not ok:
        P("**BLOCKED** (parity)"); return

    def paired(bench, seeds, streams, a, b, m="h"):
        x = w.loc[bench]
        x = x[x.index.get_level_values("seed").isin(seeds) & x.index.get_level_values("stream").isin(streams)]
        diff = x[(m, a)] - x[(m, b)]
        cl = [f"{s}|{t}" for s, t in zip(diff.index.get_level_values("seed"), diff.index.get_level_values("stream"))]
        return diff.groupby(level=["stream", "domain"]).mean(), diff.values, cl

    INC, LAI = ("IN-C s1-3 test", "imagenet_c", [1, 2, 3], TEST), ("LAION-C s1-3", "laion_c", [1, 2, 3], ST)
    res = {}
    P("## Paired comparisons (unit = stream x domain seed-mean)\n")
    P("| Comparison | set | mean dH | CI95 | wins | mean dAUROC |"); P("|---|---|---|---|---|---|")
    pairs = [("FCLW", "FC-300"), ("FCLW", "T"), ("FCLW", "PACE"), ("FCLW-S", "FC-300"), ("FCLW-OT", "FCLW"),
             ("FCLW-GEO", "FCLW"), ("FCLW-OT", "PACE"), ("FCLW-GEO", "PACE"), ("FC-30k", "T"), ("T", "PACE")]
    for name, bench, seeds, streams in (INC, LAI):
        for a, b in pairs:
            u, raw, cl = paired(bench, seeds, streams, a, b)
            ua, _, _ = paired(bench, seeds, streams, a, b, "auroc")
            ci = boot_ci(raw, cl)
            r = res[(name, a, b)] = dict(dh=float(u.mean()), lo=float(ci[0]), hi=float(ci[1]), wins=int((u > 0).sum()),
                                         n=len(u), dauc=float(ua.mean()))
            P(f"| {a} - {b} | {name} | {r['dh']:+.3f} | [{r['lo']:+.3f}, {r['hi']:+.3f}] | {r['wins']}/{r['n']} | {r['dauc']:+.2f} |")
    g = lambda a, b, n=INC[0]: res[(n, a, b)]  # noqa: E731
    L = LAI[0]
    L1 = g("FCLW", "FC-300")["dh"] >= 0.50 and g("FCLW", "FC-300")["lo"] > 0 and g("FCLW", "FC-300")["wins"] >= 45
    L2 = g("FCLW", "T")["dh"] >= 0.50 and g("FCLW", "T")["lo"] > 0
    L3 = g("FCLW", "PACE")["dh"] >= 0.30
    L4 = g("FCLW", "T", L)["dh"] >= 0 and g("FCLW", "PACE", L)["dh"] >= 0.30
    rec = g("FCLW", "T")["dh"] / g("FC-30k", "T")["dh"] if g("FC-30k", "T")["dh"] else float("nan")

    P("\n## Per stream (seed mean; dAUROC / dH)\n")
    P("| bench | stream | T H | FCLW - T | FCLW - PACE | FCLW - FC-300 | FCLW-OT - FCLW | FCLW-GEO - FCLW | FC-30k - T |")
    P("|---|---|---|---|---|---|---|---|---|")
    for bench in ("imagenet_c", "laion_c"):
        for st in ST:
            x = w.loc[bench]; x = x[x.index.get_level_values("stream") == st]
            f = lambda a, b: f"{(x[('auroc', a)] - x[('auroc', b)]).mean():+.2f} / {(x[('h', a)] - x[('h', b)]).mean():+.2f}"  # noqa: E731
            P(f"| {bench} | {st} | {x[('h', 'T')].mean():.2f} | {f('FCLW', 'T')} | {f('FCLW', 'PACE')} | {f('FCLW', 'FC-300')} | "
              f"{f('FCLW-OT', 'FCLW')} | {f('FCLW-GEO', 'FCLW')} | {f('FC-30k', 'T')} |")
    P("\n## Means per arm (ACC / AUROC / H)\n")
    for name, bench, seeds, streams in (INC, ("IN-C s1-3 all", "imagenet_c", [1, 2, 3], ST), LAI):
        x = w.loc[bench]; x = x[x.index.get_level_values("seed").isin(seeds) & x.index.get_level_values("stream").isin(streams)]
        P(f"- {name}: " + "; ".join(f"{a} {x[('acc', a)].mean():.2f}/{x[('auroc', a)].mean():.2f}/{x[('h', a)].mean():.2f}"
                                    for a in ARMS + OLD))
    P(f"\nRecovered fraction of FC-30k gain on IN-C: (FCLW - T) / (FC-30k - T) = {rec:.2f}")
    v = L1 and L2 and L3 and L4
    P("\n## Verdict\n")
    P(f"- L1 FCLW - FC-300 IN-C dH {g('FCLW', 'FC-300')['dh']:+.3f} CI lo {g('FCLW', 'FC-300')['lo']:+.3f} wins "
      f"{g('FCLW', 'FC-300')['wins']}/75: {'pass' if L1 else 'fail'} (>= +0.50, CI lo > 0, >= 45)")
    P(f"- L2 FCLW - T IN-C dH {g('FCLW', 'T')['dh']:+.3f} CI lo {g('FCLW', 'T')['lo']:+.3f}: {'pass' if L2 else 'fail'} (>= +0.50, CI lo > 0)")
    P(f"- L3 FCLW - PACE IN-C dH {g('FCLW', 'PACE')['dh']:+.3f}: {'pass' if L3 else 'fail'} (>= +0.30)")
    P(f"- L4 LAION FCLW - T {g('FCLW', 'T', L)['dh']:+.3f} (>= 0), FCLW - PACE {g('FCLW', 'PACE', L)['dh']:+.3f} (>= +0.30): "
      f"{'pass' if L4 else 'fail'}")
    if not v and L1 and not L2:
        P("- Record: the FC-300 failure was the estimator, but a 300-row budget is still not enough.")
    if v:
        cand = [a for a in ("FCLW-OT", "FCLW-GEO") if g(a, "FCLW")["dh"] >= 0.30 and g(a, "FCLW")["lo"] > 0
                and g(a, "FCLW", L)["dh"] >= 0]
        best = max(cand, key=lambda a: g(a, "FCLW")["dh"]) if cand else "FCLW"
        P(f"- Secondary: configuration to port = **{best}**")
    P(f"\n**{'GO' if v else 'NO-GO'}**")


if __name__ == "__main__":
    {"smoke": lambda: smoke(), "job": lambda: job(sys.argv[2], int(sys.argv[3])), "report": lambda: report()}[sys.argv[1]]()
