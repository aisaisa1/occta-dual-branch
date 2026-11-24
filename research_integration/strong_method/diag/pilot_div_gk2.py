"""Pilot C1 (adaptation-divergence score) and C2 (mixture-gated K2); spec frozen in strong_method/PILOT_DIV_GK2.md.
CPU, read-only, stored logits; roots/env identical to port_5080/tables_part2.py. Labels only for offline evaluation.
  PYTHONIOENCODING=utf-8 python -B -m research_integration.strong_method.diag.pilot_div_gk2 --bench imagenet_c > <md>
Env: PD_OUT (json path), PD_STREAMS (comma list, smoke only).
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
ARMS = ["DOCO+P1", "F", "F+K2", "F+GK2", "PACE", "PACE+GK2", "T", "T+DIV", "T+GK2", "T+GK2+DIV"]
DIAG = ["diag:-JS", "diag:agree", "diag:-|dE|"]


class GK2(FK.K2):
    """K2 whose batch moments are weighted by the known posterior of an online 2-component mixture on a gate score."""

    def __init__(s):
        super().__init__(); s.z = (RunningZ(), RunningZ()); s.mix = None

    def _post(s, g):
        if s.mix is None:
            o = np.sort(g); h = len(g) // 2
            s.mix = [0.5, o[h:].mean(), o[h:].var() + 1e-3, o[:h].mean(), o[:h].var() + 1e-3]
        pk, mk, vk, mu, vu = s.mix
        lk = np.log(pk) - 0.5 * np.log(2 * np.pi * vk) - (g - mk) ** 2 / (2 * vk)
        lu = np.log(1 - pk) - 0.5 * np.log(2 * np.pi * vu) - (g - mu) ** 2 / (2 * vu)
        w = 1 / (1 + np.exp(np.clip(lu - lk, -50, 50)))
        nk, nu = w.sum(), (1 - w).sum()
        mk2 = (w @ g) / nk if nk > 1e-6 else mk; mu2 = ((1 - w) @ g) / nu if nu > 1e-6 else mu
        vk2 = (w @ (g - mk2) ** 2) / nk if nk > 1e-6 else vk; vu2 = ((1 - w) @ (g - mu2) ** 2) / nu if nu > 1e-6 else vu
        new = [w.mean(), mk2, vk2, mu2, vu2]
        m = [0.9 * a + 0.1 * b for a, b in zip(s.mix, new)]
        m[0] = float(np.clip(m[0], 0.02, 0.98)); m[2] = max(m[2], 1e-3); m[4] = max(m[4], 1e-3)
        if m[1] < m[3]:
            m = [1 - m[0], m[3], m[4], m[1], m[2]]
        s.mix = m
        return w

    def __call__(s, L, Ld):
        g = s.z[0](lse(L)) + s.z[1](lse(Ld))
        f = (L.astype(np.float64) - FK.B) @ FK.PINV.T; out = np.empty_like(f)
        for i in range(0, len(f), BS):
            x = f[i:i + BS]; w = s._post(g[i:i + BS]); sw = w.sum()
            if sw < 1e-3:
                mu, sd = x.mean(0), x.std(0) + 1e-6
            else:
                mu = (w @ x) / sw; sd = np.sqrt((w @ (x - mu) ** 2) / sw) + 1e-6
            s.mu = mu if s.mu is None else 0.9 * s.mu + 0.1 * mu
            s.sd = sd if s.sd is None else 0.9 * s.sd + 0.1 * sd
            out[i:i + BS] = (x - s.mu) / s.sd * FK.SD_SRC + FK.MU_SRC
        return out @ FK.W.T + FK.B


def js(la, lb):
    """Jensen-Shannon divergence between softmax rows given log-softmax inputs."""
    p, q = np.exp(la), np.exp(lb); lm = np.log(0.5 * (p + q) + 1e-300)
    return 0.5 * (p * (la - lm)).sum(1) + 0.5 * (q * (lb - lm)).sum(1)


class System:
    def __init__(s, has_all):
        s.has_all = has_all
        s.k1, s.k2, s.g1, s.g2 = FK.K2(), FK.K2(), GK2(), GK2()
        s.z = {a: tuple(RunningZ() for _ in range(3)) for a in ARMS}

    def step(s, L0, L1, L2, Ld):
        lpd, ed = logsm(Ld), lse(Ld)
        K1, G1 = s.k1(L1), s.g1(L1, Ld)
        lk1, lg1 = logsm(K1), logsm(G1); ek1, eg1 = lse(K1), lse(G1)
        Z = s.z
        cls = {"DOCO+P1": logsm(L0), "F": logsm(L1), "F+K2": lk1, "F+GK2": lg1, "PACE": (lk1 + lpd) / 2, "PACE+GK2": (lg1 + lpd) / 2}
        det = {"DOCO+P1": lse(L0), "F": lse(L1), "F+K2": ek1, "F+GK2": eg1,
               "PACE": Z["PACE"][0](ek1) + Z["PACE"][1](ed), "PACE+GK2": Z["PACE+GK2"][0](eg1) + Z["PACE+GK2"][1](ed)}
        diag = {}
        if s.has_all:
            K2a, G2a = s.k2(L2), s.g2(L2, Ld)
            lk2, lg2 = logsm(K2a), logsm(G2a); ek2, eg2 = lse(K2a), lse(G2a)
            d, dg = js(lk1, lk2), js(lg1, lg2)
            cls.update({"T": cls["PACE"], "T+DIV": cls["PACE"], "T+GK2": cls["PACE+GK2"], "T+GK2+DIV": cls["PACE+GK2"]})
            det["T"] = Z["T"][0](ek2) + Z["T"][1](ed)
            det["T+DIV"] = Z["T+DIV"][0](ek2) + Z["T+DIV"][1](ed) - Z["T+DIV"][2](d)
            det["T+GK2"] = Z["T+GK2"][0](eg2) + Z["T+GK2"][1](ed)
            det["T+GK2+DIV"] = Z["T+GK2+DIV"][0](eg2) + Z["T+GK2+DIV"][1](ed) - Z["T+GK2+DIV"][2](dg)
            diag = {"diag:-JS": -d, "diag:agree": (lk1.argmax(1) == lk2.argmax(1)).astype(float), "diag:-|dE|": -np.abs(ek2 - ek1)}
        return cls, det, diag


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
            for a, sc in diag.items():
                rec[f"r{r:.2f}:{a}|auroc"] = 100 * float(roc_auc_score(kn, sc))
        out.append(rec)
    return out


def units(recs):
    g = {}
    for r in recs:
        g.setdefault((r["stream"], r["d"]), []).append(r)
    return {k: {kk: float(np.mean([x[kk] for x in v])) for kk in v[0] if "|" in kk} for k, v in g.items()}


def contrast(U, a, b, m="h", ratios=("0.50",)):
    d = np.array([np.mean([u[f"r{r}:{a}|{m}"] - u[f"r{r}:{b}|{m}"] for r in ratios]) for u in U.values()])
    p = float(wilcoxon(d).pvalue) if not np.allclose(d, 0) else 1.0
    return float(d.mean()), p, int((d > 0).sum()), len(d)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--bench", required=True, choices=["imagenet_c", "laion_c"]); a = ap.parse_args()
    t0 = time.perf_counter(); recs = []; miss = []
    for st in os.environ.get("PD_STREAMS", ",".join(T.ST)).split(","):
        for seed in (1, 2, 3):
            r = run_stream(a.bench, st, seed)
            (recs.extend(r) if r else miss.append(f"{st} s{seed}"))
            print(f"{a.bench} {st} s{seed} {'ok' if r else 'MISSING'} {time.perf_counter() - t0:6.0f}s", file=sys.stderr, flush=True)
    U = units(recs); R = [f"{r:.2f}" for r in RATIOS]; P = print
    role = "dev" if a.bench == "imagenet_c" else "held-out"
    P(f"# Pilot C1 (DIV) + C2 (GK2), {a.bench} ({role}), {T.MACHINE}, seeds 1-3\n")
    P(f"Spec frozen in research_integration/strong_method/PILOT_DIV_GK2.md. Units = {len(U)} (stream x domain, seed mean).")
    if miss:
        P("\n**Missing (skipped):** " + ", ".join(miss))
    P("\n## Means per unknown fraction (ACC / AUROC / H)\n")
    P("| Arm | " + " | ".join(f"π_u={r}" for r in R) + " | mean H over ratios |"); P("|---|" + "---:|" * (len(R) + 1))
    for arm in ARMS:
        cells = [f"{np.mean([u[f'r{r}:{arm}|acc'] for u in U.values()]):.2f} / {np.mean([u[f'r{r}:{arm}|auroc'] for u in U.values()]):.2f} / "
                 f"{np.mean([u[f'r{r}:{arm}|h'] for u in U.values()]):.2f}" for r in R]
        P(f"| {arm} | " + " | ".join(cells) + f" | {np.mean([u[f'r{r}:{arm}|h'] for u in U.values() for r in R]):.2f} |")
    P("\nDiagnostics, standalone AUROC: " + "; ".join(
        f"{dg} " + "/".join(f"{np.mean([u[f'r{r}:{dg}|auroc'] for u in U.values()]):.2f}" for r in R) for dg in DIAG) + " (per ratio)")
    P("\n## Contrasts (mean Δ, Wilcoxon p, wins/units)\n")
    P("| Contrast | ratio | ΔH | p | wins | ΔACC | ΔAUROC |"); P("|---|---|---:|---:|---:|---:|---:|")
    rows = [("T+DIV", "T"), ("T+GK2", "T"), ("T+GK2+DIV", "T"), ("T", "PACE"), ("T+DIV", "PACE"), ("T+GK2+DIV", "PACE"),
            ("PACE+GK2", "PACE"), ("F+GK2", "F"), ("F+K2", "F"), ("T+GK2+DIV", "DOCO+P1")]
    for x, y in rows:
        for rs in [[r] for r in R] + [R]:
            h = contrast(U, x, y, "h", rs); ac = contrast(U, x, y, "acc", rs)[0]; au = contrast(U, x, y, "auroc", rs)[0]
            P(f"| {x} − {y} | {'mean' if len(rs) > 1 else rs[0]} | {h[0]:+.2f} | {h[1]:.2g} | {h[2]}/{h[3]} | {ac:+.2f} | {au:+.2f} |")
    # frozen criteria
    c1a = np.mean([u["r0.50:diag:-JS|auroc"] for u in U.values()]) > 50
    h50 = contrast(U, "T+DIV", "T", "h"); au50 = contrast(U, "T+DIV", "T", "auroc")[0]
    c1b = h50[0] > 0 and h50[1] < 0.05 and au50 >= 0.30
    c1c = all(contrast(U, "T+DIV", "T", "h", [r])[0] >= -0.10 for r in ("0.10", "0.25", "0.75"))
    g10 = contrast(U, "F+GK2", "F", "auroc", ["0.10"])[0]; k10 = contrast(U, "F+K2", "F", "auroc", ["0.10"])[0]
    c2a = g10 >= 0 and g10 > k10
    hm_ = contrast(U, "T+GK2", "T", "h", R); c2b = hm_[0] > 0 and hm_[1] < 0.05
    c2c = contrast(U, "T+GK2", "T", "h")[0] >= -0.10
    P(f"\n## Verdict ({role})\n")
    if role == "dev":
        P(f"- C1 (a) AUROC(-JS) > 50: {c1a}; (b) ΔH {h50[0]:+.2f} p={h50[1]:.2g} ΔAUROC {au50:+.2f}: {c1b}; (c) no harm at other ratios: {c1c}"
          f" → **C1 {'PASS' if c1a and c1b and c1c else 'FAIL'}**")
        P(f"- C2 (a) ΔAUROC@0.10 F+GK2 {g10:+.2f} vs F+K2 {k10:+.2f}: {c2a}; (b) ratio-mean ΔH {hm_[0]:+.2f} p={hm_[1]:.2g}: {c2b};"
          f" (c) ΔH@0.50 ≥ −0.10: {c2c} → **C2 {'PASS' if c2a and c2b and c2c else 'FAIL'}**")
    else:
        P(f"- C1 primary (ΔH T+DIV − T at 0.50): {h50[0]:+.2f}, p={h50[1]:.2g} → {'confirmed' if h50[0] > 0 and h50[1] < 0.05 else 'not confirmed'}"
          " (claim only if C1 passed dev)")
        P(f"- C2 primary (ratio-mean ΔH T+GK2 − T): {hm_[0]:+.2f}, p={hm_[1]:.2g} → {'confirmed' if c2b else 'not confirmed'}"
          " (claim only if C2 passed dev)")
    out = Path(os.environ.get("PD_OUT", str(T.REPO / f"research_integration/strong_method/logs/pilot_div_gk2_{a.bench}.json")))
    out.write_text(json.dumps({"bench": a.bench, "machine": T.MACHINE, "missing": miss, "records": recs}, indent=0))


if __name__ == "__main__":
    main()
