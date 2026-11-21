"""Retrospective method-level OS-UR validation (METRIC_AUDIT.md section 5). CPU, read-only, 3060 data. Labels for evaluation only.

Per arm A vs reference R (DOCO A0, same seed) on identical samples, Places365, 15 domains:
  label-free coverage-matched threshold per domain (each model accepts a fraction c of the domain by its own energy);
  K = known correctly classified AND accepted; U = unknown rejected; per window of WIN batches:
  dK_w = mean_known(K_A - K_R), dU_w = mean_unknown(U_A - U_R).
Summaries: Net_K, Net_U, help / harm rates, CVaR_10 of (dK + dU) / 2, conflict rate; H (energy) per arm.
GO / NO-GO exactly as fixed in METRIC_AUDIT.md (committed before this script was run).
  python -B -m research_integration.metric_audit.paired_reliability
"""
from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.stats import kendalltau
from sklearn.metrics import roc_auc_score

P1 = Path("E:/DOCO_PREPROCESSING/FULL_TABLE1_CLEAN/P1/places365/domains")
RUNS = Path("E:/DOCO_SM/runs")
OUTD = Path(__file__).resolve().parent
WIN = 10
COVS = (0.4, 0.5, 0.6)
NBOOT = 1000
ARMS1 = ["A0X", "A0_ALL", "ML", "PO", "PO_LR", "PO_LR_ALL", "PO_LR_DP10", "PO_LR_DP20", "PS_LR", "SS", "SS10"]
ARMS3 = ["PO_LR", "PS_LR"]
DOMS = sorted(p.name for p in P1.iterdir() if p.is_dir())


def lse(l):
    l = l.astype(np.float64)
    m = l.max(1)
    return m + np.log(np.exp(l - m[:, None]).sum(1))


def load(tag, arm, k):
    if arm == "A0" and tag == "main":
        z = np.load(P1 / k / "samples.npz")
    else:
        z = np.load(RUNS / tag / "places365" / arm / k / "outputs.npz")
    return z["logits"], z["labels"]


def indicators(L, y, c):
    s = lse(L)
    tau = np.quantile(s, 1 - c)
    acc = s >= tau
    kn = y >= 0
    return ((L.argmax(1) == y) & acc).astype(float), (~acc).astype(float), kn, s


def run_tag(tag, arms, c):
    """Returns per-arm window arrays (dK, dU) aligned across arms, and per-arm H."""
    win = {a: ([], []) for a in arms}
    hs = {a: [] for a in ["A0"] + arms}
    for k in DOMS:
        LR, y = load(tag, "A0", k)
        kR, uR, kn, sR = indicators(LR, y, c)
        accR = float((LR.argmax(1)[kn] == y[kn]).mean())
        aucR = roc_auc_score(kn, sR)
        hs["A0"].append(2 * accR * aucR / (accR + aucR))
        b = np.arange(len(y)) // 64 // WIN
        for a in arms:
            LA, yA = load(tag, a, k)
            assert np.array_equal(yA, y), (tag, a, k)
            kA, uA, _, sA = indicators(LA, y, c)
            accA = float((LA.argmax(1)[kn] == y[kn]).mean())
            aucA = roc_auc_score(kn, sA)
            hs[a].append(2 * accA * aucA / (accA + aucA))
            for w in np.unique(b):
                m = b == w
                mk, mu = m & kn, m & ~kn
                if mk.sum() == 0 or mu.sum() == 0:
                    continue
                win[a][0].append(float((kA - kR)[mk].mean()))
                win[a][1].append(float((uA - uR)[mu].mean()))
    out = {a: (np.array(win[a][0]), np.array(win[a][1])) for a in arms}
    return out, {a: 100 * float(np.mean(v)) for a, v in hs.items()}


def cvar(x, q=0.10):
    n = max(1, int(np.ceil(q * len(x))))
    return float(np.sort(x)[:n].mean())


def summarise(dk, du):
    g = (dk + du) / 2
    return {"Net_K": 100 * dk.mean(), "Net_U": 100 * du.mean(), "help_K": 100 * (dk > 0).mean(), "harm_K": 100 * (dk < 0).mean(),
            "help_U": 100 * (du > 0).mean(), "harm_U": 100 * (du < 0).mean(), "CVaR10": 100 * cvar(g),
            "conflict": 100 * (dk * du < 0).mean(), "n_win": len(dk)}


def boot_ci(f, n, rng):
    vals = np.array([f(rng.integers(0, n, n)) for _ in range(NBOOT)])
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def main():
    rng = np.random.default_rng(0)
    report = {}
    lines = []
    P = lines.append
    for c in COVS:
        P(f"\n===== coverage c = {c} (label-free, per domain), window {WIN} batches, reference = DOCO A0 (seed 1)")
        W, H = run_tag("main", ARMS1, c)
        n = len(next(iter(W.values()))[0])
        S = {a: summarise(*W[a]) for a in ARMS1}
        cis = {}
        for a in ARMS1:
            dk, du = W[a]
            cis[a] = {"Net_K": boot_ci(lambda i: 100 * dk[i].mean(), n, rng), "Net_U": boot_ci(lambda i: 100 * du[i].mean(), n, rng)}
        P(f"  {'arm':11s} {'H':>6s} {'dH':>6s} | {'Net_K':>6s} [95% CI]        {'Net_U':>6s} [95% CI]        | help/harm K   help/harm U   CVaR10  conflict")
        for a in sorted(ARMS1, key=lambda a: -H[a]):
            s = S[a]
            P(f"  {a:11s} {H[a]:6.2f} {H[a] - H['A0']:+6.2f} | {s['Net_K']:+6.2f} [{cis[a]['Net_K'][0]:+.2f},{cis[a]['Net_K'][1]:+.2f}]"
              f"  {s['Net_U']:+6.2f} [{cis[a]['Net_U'][0]:+.2f},{cis[a]['Net_U'][1]:+.2f}] | {s['help_K']:4.1f}/{s['harm_K']:4.1f}"
              f"   {s['help_U']:4.1f}/{s['harm_U']:4.1f}   {s['CVaR10']:+6.2f}  {s['conflict']:5.1f}")
        P(f"  A0 (ref)    {H['A0']:6.2f}")
        hs = [H[a] for a in ARMS1]
        cv = [S[a]["CVaR10"] for a in ARMS1]
        tau_k = float(kendalltau(hs, cv).statistic)
        rev = []
        for a, b in combinations(ARMS1, 2):
            if abs(H[a] - H[b]) < 0.5:
                continue
            hi, lo = (a, b) if H[a] > H[b] else (b, a)
            ga, gb = (W[hi][0] + W[hi][1]) / 2, (W[lo][0] + W[lo][1]) / 2
            d = S[hi]["CVaR10"] - S[lo]["CVaR10"]
            if d < 0:
                ci = boot_ci(lambda i: 100 * (cvar(ga[i]) - cvar(gb[i])), n, rng)
                rev.append({"higher_H": hi, "lower_H": lo, "dH": H[hi] - H[lo], "dCVaR": d, "ci": ci, "ci_excl_0": ci[1] < 0})
        conf = [a for a in ARMS1 if (cis[a]["Net_K"][0] > 0 and cis[a]["Net_U"][1] < 0) or (cis[a]["Net_K"][1] < 0 and cis[a]["Net_U"][0] > 0)]
        P(f"  Kendall tau(H order, CVaR10 order) = {tau_k:+.3f}")
        P(f"  H-vs-CVaR10 reversals (|dH| >= 0.5): " + ("; ".join(f"{r['higher_H']}>{r['lower_H']} dH {r['dH']:+.2f} dCVaR {r['dCVaR']:+.2f}"
                                                           f" CI [{r['ci'][0]:+.2f},{r['ci'][1]:+.2f}]{' *' if r['ci_excl_0'] else ''}" for r in rev) or "none"))
        P(f"  channel conflict (Net_K and Net_U opposite sign, both CI excl. 0): {conf or 'none'}")
        report[f"c{c}"] = {"H": H, "summary": S, "ci": cis, "kendall": tau_k, "reversals": rev, "conflict_arms": conf}
    # 3-seed check for PO_LR / PS_LR at c = 0.5
    P("\n===== 3 seeds (A0, PO_LR, PS_LR), c = 0.5")
    seed_rows = {}
    for tag in ("main", "seed2", "seed3"):
        W, H = run_tag(tag, ARMS3, 0.5)
        S = {a: summarise(*W[a]) for a in ARMS3}
        seed_rows[tag] = {"H": H, "summary": S}
        P(f"  {tag:6s} " + " | ".join(f"{a}: H {H[a]:.2f} (dH {H[a] - H['A0']:+.2f}) Net_K {S[a]['Net_K']:+.2f} Net_U {S[a]['Net_U']:+.2f}"
                                      f" CVaR10 {S[a]['CVaR10']:+.2f}" for a in ARMS3))
    hh = [seed_rows[t]["H"]["PO_LR"] - seed_rows[t]["H"]["PS_LR"] for t in seed_rows]
    cc = [seed_rows[t]["summary"]["PO_LR"]["CVaR10"] - seed_rows[t]["summary"]["PS_LR"]["CVaR10"] for t in seed_rows]
    seed_rev = all(abs(x) >= 0.5 for x in hh) and all(np.sign(x) != np.sign(y) for x, y in zip(hh, cc))
    P(f"  PO_LR - PS_LR per seed: dH {', '.join(f'{x:+.2f}' for x in hh)}; dCVaR10 {', '.join(f'{x:+.2f}' for x in cc)};"
      f" reversal in all 3 seeds: {seed_rev}")
    report["seeds"] = seed_rows
    r5 = report["c0.5"]
    cond1 = any(r["ci_excl_0"] for r in r5["reversals"]) or seed_rev
    cond2 = len(r5["conflict_arms"]) > 0
    nogo = r5["kendall"] >= 0.9 and not cond2
    decision = "GO" if (cond1 and cond2) else ("NO-GO" if nogo else "NOT GO (neither GO nor the NO-GO pattern)")
    P(f"\n===== PREREGISTERED decision (c = 0.5): cond1 reversal {cond1}, cond2 channel conflict {cond2},"
      f" Kendall {r5['kendall']:+.3f} -> {decision}")
    P("Notes: method-level paired variant vs DOCO, not per-update OS-UR (needs replay); coverage-matched threshold uses the whole"
      " domain (offline evaluation, label-free); single stream (Places365); seed-1 arms bootstrap over windows.")
    txt = "\n".join(lines)
    print(txt)
    (OUTD / "PAIRED_RELIABILITY_REPORT.txt").write_text(txt)
    (OUTD / "PAIRED_RELIABILITY_RESULTS.json").write_text(json.dumps(report, indent=1, default=float))


if __name__ == "__main__":
    main()
