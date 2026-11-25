"""Pilot C3: reliability-adaptive DINOv2 fusion weights; spec frozen in strong_method/PILOT_AW.md.
CPU, read-only, stored logits; roots/env identical to port_5080/tables_part2.py. Labels only for offline evaluation.
  PYTHONIOENCODING=utf-8 python -B -m research_integration.strong_method.diag.pilot_aw --bench imagenet_c > <md>
Env: PA_OUT (json path), PA_STREAMS (comma list, smoke only).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon
from sklearn.metrics import roc_auc_score

from research_integration.dual_backbone.final_system import RunningZ, hm, logsm, lse
from research_integration.port_5080 import tables_part2 as T
from research_integration.port_5080.mechanism_factors import RATIOS, subsample
from research_integration.strong_method.diag import final_tables_k2 as FK

BS = 64
ARMS = ["DOCO+P1", "DINOv2-L", "F+K2", "PACE", "PACE+AW", "PACE+AWcls", "PACE+AWdet", "T", "T+AW"]
HARMED = {"imagenet_c": {4, 12}, "laion_c": {0, 1, 5}}
LOGC = np.log(1000.0)


def otsu_eta(z):
    """Otsu between-class variance / total variance of a 1-D sample (0 if constant)."""
    s = np.sort(z); n = len(s); tv = s.var()
    if tv <= 1e-12 or n < 2:
        return 0.0
    c = np.cumsum(s); k = np.arange(1, n); w0 = k / n; m0 = c[:-1] / k; m1 = (c[-1] - c[:-1]) / (n - k)
    return float((w0 * (1 - w0) * (m0 - m1) ** 2).max() / tv)


class Ema:
    def __init__(s):
        s.v = None

    def __call__(s, x):
        s.v = x if s.v is None else 0.9 * s.v + 0.1 * x
        return s.v


def ent(lp):
    return float((-(np.exp(lp) * lp).sum(1)).mean() / LOGC)


class AW:
    """Per-batch adaptive weights for one fused system (own EMA and RunningZ state)."""

    def __init__(s):
        s.ecls, s.ev, s.ed = Ema(), Ema(), Ema(); s.zv, s.zd = RunningZ(), RunningZ()

    def cls(s, lv, ld):
        out = np.empty_like(lv); wd = []
        for i in range(0, len(lv), BS):
            a, b = lv[i:i + BS], ld[i:i + BS]
            iv, idd = 1 / max(ent(a), 1e-6), 1 / max(ent(b), 1e-6)
            w = s.ecls(idd / (iv + idd)); wd.append(w)
            out[i:i + BS] = (1 - w) * a + w * b
        return out, float(np.mean(wd))

    def det(s, ev, ed):
        zv, zd = s.zv(ev), s.zd(ed); out = np.empty_like(zv); wd = []
        for i in range(0, len(zv), BS):
            a, b = zv[i:i + BS], zd[i:i + BS]
            hv, hd = s.ev(otsu_eta(a)), s.ed(otsu_eta(b)); t = hv + hd
            w = 0.5 if t <= 1e-12 else hd / t; wd.append(w)
            out[i:i + BS] = 2 * ((1 - w) * a + w * b)
        return out, float(np.mean(wd))


class System:
    def __init__(s, has_all):
        s.has_all, s.k1, s.k2 = has_all, FK.K2(), FK.K2()
        s.z = {a: (RunningZ(), RunningZ()) for a in ("PACE", "PACE+AWcls", "T")}
        s.aw = {a: AW() for a in ("PACE+AW", "PACE+AWcls", "PACE+AWdet", "T+AW")}

    def step(s, L0, L1, L2, Ld):
        K1 = s.k1(L1); lk, lpd = logsm(K1), logsm(Ld); ek, ed = lse(K1), lse(Ld); Z = s.z; A = s.aw
        fixed = (lk + lpd) / 2
        c_aw, wc = A["PACE+AW"].cls(lk, lpd); c_awc, _ = A["PACE+AWcls"].cls(lk, lpd)
        d_aw, wdt = A["PACE+AW"].det(ek, ed); d_awd, _ = A["PACE+AWdet"].det(ek, ed)
        cls = {"DOCO+P1": logsm(L0), "DINOv2-L": lpd, "F+K2": lk, "PACE": fixed, "PACE+AW": c_aw, "PACE+AWcls": c_awc, "PACE+AWdet": fixed}
        det = {"DOCO+P1": lse(L0), "DINOv2-L": ed, "F+K2": ek, "PACE": Z["PACE"][0](ek) + Z["PACE"][1](ed), "PACE+AW": d_aw,
               "PACE+AWcls": Z["PACE+AWcls"][0](ek) + Z["PACE+AWcls"][1](ed), "PACE+AWdet": d_awd}
        if s.has_all:
            e2 = lse(s.k2(L2)); c_t, _ = A["T+AW"].cls(lk, lpd); d_t, _ = A["T+AW"].det(e2, ed)
            cls.update({"T": fixed, "T+AW": c_t}); det.update({"T": Z["T"][0](e2) + Z["T"][1](ed), "T+AW": d_t})
        return cls, det, {"w_dino_cls": wc, "w_dino_det": wdt}


def run_stream(bn, st, seed):
    b = T.BENCH[bn]; keys = [f"{i:02d}_{c}" for i, c in enumerate(b["corr"])]
    has_all = all(T.load_run(b, st, seed, "PO_LR_ALL", k) is not None for k in keys)
    sy = {r: System(has_all) for r in RATIOS}; out = []
    for d, k in enumerate(keys):
        za, zf, fd = T.load_a0(b, st, seed, k), T.load_run(b, st, seed, "PO_LR", k), b["dino"] / st / f"{k}.npz"
        if za is None or zf is None or not fd.is_file() or not has_all:
            return None
        y = zf["labels"]; zd = np.load(fd)
        assert np.array_equal(za["labels"], y) and np.array_equal(zd["labels"], y), (bn, st, seed, k)
        L0, L1, L2, Ld = za["logits"], zf["logits"], T.load_run(b, st, seed, "PO_LR_ALL", k)["logits"], zd["logits"]
        rec = {"stream": st, "seed": seed, "d": d, "domain": k}
        for r in RATIOS:
            idx = subsample(y, r, np.random.default_rng(int(1e6 * r) + 100 * seed + 7 * d + T.ST.index(st)))
            cls, det, diag = sy[r].step(L0[idx], L1[idx], L2[idx], Ld[idx])
            yy = y[idx]; kn = yy >= 0
            for a in ARMS:
                acc = 100 * float((cls[a].argmax(1)[kn] == yy[kn]).mean()); u = 100 * float(roc_auc_score(kn, det[a]))
                rec[f"r{r:.2f}:{a}|acc"] = acc; rec[f"r{r:.2f}:{a}|auroc"] = u; rec[f"r{r:.2f}:{a}|h"] = 100 * hm(acc / 100, u / 100)
            for kk, v in diag.items():
                rec[f"r{r:.2f}:{kk}"] = v
        out.append(rec)
    return out


def units(recs):
    g = {}
    for r in recs:
        g.setdefault((r["stream"], r["d"]), []).append(r)
    return {k: {kk: float(np.mean([x[kk] for x in v])) for kk in v[0] if kk.startswith("r")} for k, v in g.items()}


def contrast(U, a, b, m="h", ratios=("0.50",), keep=None):
    d = np.array([np.mean([u[f"r{r}:{a}|{m}"] - u[f"r{r}:{b}|{m}"] for r in ratios]) for k, u in U.items() if keep is None or k[1] in keep])
    if len(d) == 0:
        return float("nan"), 1.0, 0, 0
    p = float(wilcoxon(d).pvalue) if len(d) > 1 and not np.allclose(d, 0) else 1.0
    return float(d.mean()), p, int((d > 0).sum()), len(d)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--bench", required=True, choices=["imagenet_c", "laion_c"]); a = ap.parse_args()
    t0 = time.perf_counter(); recs = []; miss = []
    for st in os.environ.get("PA_STREAMS", ",".join(T.ST)).split(","):
        for seed in (1, 2, 3):
            r = run_stream(a.bench, st, seed)
            (recs.extend(r) if r else miss.append(f"{st} s{seed}"))
            print(f"{a.bench} {st} s{seed} {'ok' if r else 'MISSING'} {time.perf_counter() - t0:6.0f}s", file=sys.stderr, flush=True)
    U = units(recs); R = [f"{r:.2f}" for r in RATIOS]; P = print; corr = T.BENCH[a.bench]["corr"]; harm = HARMED[a.bench]
    role = "dev" if a.bench == "imagenet_c" else "semi-held-out (fusion instability seen in the mechanism analysis)"
    P(f"# Pilot C3 (AW, adaptive DINOv2 fusion weights), {a.bench} ({role}), {T.MACHINE}, seeds 1-3\n")
    P(f"Spec frozen in research_integration/strong_method/PILOT_AW.md. Units = {len(U)} (stream x domain, seed mean).")
    if miss:
        P("\n**Missing (skipped):** " + ", ".join(miss))
    P("\n## Means per unknown fraction (ACC / AUROC / H)\n")
    P("| Arm | " + " | ".join(f"π_u={r}" for r in R) + " | mean H |"); P("|---|" + "---:|" * (len(R) + 1))
    for arm in ARMS:
        cells = [" / ".join(f"{np.mean([u[f'r{r}:{arm}|{m}'] for u in U.values()]):.2f}" for m in ("acc", "auroc", "h")) for r in R]
        P(f"| {arm} | " + " | ".join(cells) + f" | {np.mean([u[f'r{r}:{arm}|h'] for u in U.values() for r in R]):.2f} |")
    P("\n## Contrasts (mean Δ, Wilcoxon p, wins/units)\n")
    P("| Contrast | ratio | ΔH | p | wins | ΔACC | ΔAUROC |"); P("|---|---|---:|---:|---:|---:|---:|")
    for x, y in [("PACE+AW", "PACE"), ("PACE+AWcls", "PACE"), ("PACE+AWdet", "PACE"), ("T+AW", "T"), ("T+AW", "PACE"), ("T", "PACE"),
                 ("PACE+AW", "DOCO+P1"), ("T+AW", "DOCO+P1")]:
        for rs in [[r] for r in R] + [R]:
            h = contrast(U, x, y, "h", rs)
            P(f"| {x} − {y} | {'mean' if len(rs) > 1 else rs[0]} | {h[0]:+.2f} | {h[1]:.2g} | {h[2]}/{h[3]} | "
              f"{contrast(U, x, y, 'acc', rs)[0]:+.2f} | {contrast(U, x, y, 'auroc', rs)[0]:+.2f} |")
    P("\n## Per corruption at π_u=0.50: ΔH vs fixed fusion and mean DINO weight (cls / det; fixed = 0.50)\n")
    P("| d | corruption | harmed (pre-specified) | ΔH fusion (PACE − F+K2) | ΔH PACE+AW − PACE | ΔH T+AW − T | w_DINO cls | w_DINO det |")
    P("|---:|---|---|---:|---:|---:|---:|---:|")
    for d, c in enumerate(corr):
        P(f"| {d} | {c} | {'ya' if d in harm else ''} | {contrast(U, 'PACE', 'F+K2', keep={d})[0]:+.2f} | "
          f"{contrast(U, 'PACE+AW', 'PACE', keep={d})[0]:+.2f} | {contrast(U, 'T+AW', 'T', keep={d})[0]:+.2f} | "
          f"{np.mean([u['r0.50:w_dino_cls'] for k, u in U.items() if k[1] == d]):.3f} | "
          f"{np.mean([u['r0.50:w_dino_det'] for k, u in U.items() if k[1] == d]):.3f} |")
    P(f"\n## Verdict ({role})\n")
    P("PACE rows are descriptive only (PILOT_AW.md amendment A1); the confirmatory base is T.\n")
    for x in ("T",):
        m = contrast(U, f"{x}+AW", x); hh = contrast(U, f"{x}+AW", x, keep=harm)
        oth = {r: contrast(U, f"{x}+AW", x, "h", [r])[0] for r in ("0.10", "0.25", "0.75")}
        if a.bench == "imagenet_c":
            ca, cb, cc = m[0] > 0 and m[1] < 0.025, hh[0] > 0, all(v >= -0.10 for v in oth.values())
            P(f"- {x}+AW: (a) ΔH {m[0]:+.2f} p={m[1]:.2g} ({m[2]}/{m[3]}): {ca}; (b) harmed domains ΔH {hh[0]:+.2f} ({hh[3]} units): {cb}; "
              f"(c) other ratios " + ", ".join(f"{r} {v:+.2f}" for r, v in oth.items()) + f": {cc} → **{'PASS' if ca and cb and cc else 'FAIL'}**")
        else:
            ok = m[0] > 0 and m[1] < 0.05 and hh[0] > 0
            P(f"- {x}+AW: ΔH {m[0]:+.2f} p={m[1]:.2g} ({m[2]}/{m[3]}), harmed corruptions ΔH {hh[0]:+.2f} ({hh[3]} units) → "
              f"{'confirmed' if ok else 'not confirmed'} (claim only if {x}+AW passed dev)")
    out = Path(os.environ.get("PA_OUT", str(T.REPO / f"research_integration/strong_method/logs/pilot_aw_{a.bench}.json")))
    out.write_text(json.dumps({"bench": a.bench, "machine": T.MACHINE, "missing": miss, "records": recs}, indent=0))


if __name__ == "__main__":
    main()
