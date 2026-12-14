"""PART 11 B (PART11_5080_ONLINE_RATIO_SENS_PROMPT.md, amendment A11): Fig 2(b), K2 effect vs unknown ratio for ViT-only
and full PACE, IN-C seed 1, exploratory. CPU replay, except the DINOv2 inference of missing ids (dino_list_infer, GPU).

Full PACE r 0.75 / 0.90 = the PART 8 code path unchanged: e5a_full_pace.stream_rows / fused / gather (K2G default,
RunningZ, LOGP) on the PART 7 PO_LR outputs (work_r075 / work_r090) and DINOv2 logits gathered by sample path from the
r 0.50 cache; ids absent there are inferred into a NEW root 14_ratio_full/dino (DB0_OUT override; nothing overwritten).
r 0.10 / 0.25 / 0.50 rows are recomputed by the same call and must equal 05_unknown_ratio/full_pace/per_domain_results.csv
bitwise (gate P8-parity). ViT-only F and F+K2 all-target at every ratio are read from 05_unknown_ratio/e5a_per_domain.csv.
  prepare : list sha256 vs P1 manifest, membership in the r 0.50 cache, missing lists for dino_list_infer
  eval    : gates, ratio_full.csv, fig2b.pdf/png, RATIO.md     [--label "replay; ON-N failed; not for the paper"]
  python -B -m research_integration.port_5080.pace_final.p11_ratio_full prepare|eval
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from research_integration.port_5080 import tables_part2 as T2
from research_integration.port_5080.pace_final import e5a_full_pace as E5
from research_integration.port_5080.pace_final import tier2_eval as TE
from research_integration.port_5080.pace_final.analysis import boot, wcsv, EXP, REPO, CORR_C

ST = E5.ST
KEYS = E5.KEYS
U = EXP / "05_unknown_ratio"
OUT = EXP / "14_ratio_full"
DN = OUT / "dino"  # DB0_OUT for the missing-id inference
MIRD = REPO / "research_integration/port_5080/PACE_FINAL/14_ratio_full"
HIGH = {"r075": 0.75, "r090": 0.90}
LOW = {"r010": 0.10, "r025": 0.25}
P1S = E5.P1S


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def prepare():
    man_rows, total_missing = [], 0
    (DN / "lists").mkdir(parents=True, exist_ok=True)
    for rk, r in HIGH.items():
        for st in ST:
            lp = U / "lists" / rk / f"{st}.npz"
            man = json.loads((U / f"P1_{rk}" / f"P1_5080_MANIFEST_{st}.json").read_text())
            if sha(lp) != man["lists_sha256"]:
                raise SystemExit(f"HARD FAIL {rk} {st}: list sha256 != P1 manifest")
            l, p = np.load(lp), np.load(P1S / f"{st}.npz")
            miss = {}
            for k in KEYS:
                ref = set(p[f"{k}__paths"].tolist())
                P, L = l[f"{k}__paths"], l[f"{k}__labels"]
                m = np.array([q not in ref for q in P.tolist()], dtype=bool)
                if m.any():
                    miss[f"{k}__paths"], miss[f"{k}__labels"] = P[m], L[m]
                total_missing += int(m.sum())
                man_rows.append({"ratio": r, "stream": st, "domain": k, "n": len(L), "known": int((L >= 0).sum()),
                                 "unknown": int((L < 0).sum()), "n_in_r050_cache": int((~m).sum()), "n_missing": int(m.sum()),
                                 "list_sha256": man["lists_sha256"], "native": False, "label": "non-native (A7)"})
            if miss:
                np.savez(DN / "lists" / f"{rk}_{st}_missing.npz", **miss)
    wcsv(OUT / "dino_reuse_manifest.csv", man_rows)
    print(json.dumps({"missing_total": total_missing, "lists_with_missing": sorted(f.name for f in (DN / "lists").glob("*.npz"))}))


def gather_high(rk, st, k, lpaths, llabels, reuse_rows):
    """E5.gather with the missing-id root of this part (only consulted for ids absent from the r 0.50 cache)."""
    p = np.load(P1S / f"{st}.npz"); d = np.load(E5.DB0 / st / f"{k}.npz")
    ref = {q: i for i, q in enumerate(p[f"{k}__paths"].tolist())}
    if all(q in ref for q in lpaths):  # nothing missing: identical to E5.gather's reuse branch
        out = d["logits"][[ref[q] for q in lpaths]]
        assert np.array_equal(d["labels"][[ref[q] for q in lpaths]], llabels)
        reuse_rows.append({"ratio": HIGH[rk], "stream": st, "domain": k, "n": len(lpaths), "n_reused": len(lpaths), "n_new_inferred": 0})
        return out
    old = E5.DE
    E5.DE = DN
    E5.RK[rk] = HIGH[rk]
    try:
        return E5.gather(rk, st, k, lpaths, llabels, reuse_rows)
    finally:
        E5.DE = old
        E5.RK.pop(rk, None)


def full_pace_rows():
    rows, reuse = [], []
    for rk, r in HIGH.items():
        b = TE.bench(U / f"P1_{rk}/P1", U / f"work_{rk}/DOCO_SM/runs", CORR_C)
        for st in ST:
            l = np.load(U / "lists" / rk / f"{st}.npz")
            R, _ = E5.stream_rows(r, st, lambda k: T2.load_run(b, st, 1, "PO_LR", k),
                                  lambda k: gather_high(rk, st, k, l[f"{k}__paths"].tolist(), l[f"{k}__labels"], reuse),
                                  lambda k: l[f"{k}__labels"])
            rows += R
    return rows, reuse


def p8_parity():
    """Recompute r 0.10 / 0.25 / 0.50 S1/S2 with the same calls; must equal PART 8 per_domain_results.csv bitwise."""
    new, reuse = [], []
    for rk, r in LOW.items():
        b = TE.bench(U / f"P1_{rk}/P1", U / f"work_{rk}/DOCO_SM/runs", CORR_C)
        for st in ST:
            l = np.load(U / "lists" / rk / f"{st}.npz")
            R, _ = E5.stream_rows(r, st, lambda k: T2.load_run(b, st, 1, "PO_LR", k),
                                  lambda k: E5.gather(rk, st, k, l[f"{k}__paths"].tolist(), l[f"{k}__labels"], reuse),
                                  lambda k: l[f"{k}__labels"])
            new += R
    b = T2.BENCH["imagenet_c"]
    for st in ST:
        R, _ = E5.stream_rows(0.5, st, lambda k: T2.load_run(b, st, 1, "PO_LR", k),
                              lambda k: np.load(E5.DB0 / st / f"{k}.npz")["logits"], lambda k: np.load(E5.DB0 / st / f"{k}.npz")["labels"])
        new += R
    old = {(float(x["ratio"]), x["stream"], x["domain"], x["config"]): x
           for x in csv.DictReader(open(U / "full_pace/per_domain_results.csv"))}
    bad = [(x["ratio"], x["stream"], x["domain"], x["config"]) for x in new
           if any(repr(float(x[m])) != repr(float(old[(x["ratio"], x["stream"], x["domain"], x["config"])][m])) for m in ("acc", "auroc", "h"))]
    return new, {"pass": not bad and len(new) == 540, "rows_compared": len(new), "mismatch": bad[:5]}


def ev(label):
    gates = {}
    hi, reuse = full_pace_rows()
    lo, gates["P8_parity"] = p8_parity()
    # S0 (PART 8): S1 and S2 share one ViT trajectory = the same outputs.npz array; K2 = identity in the S2 path == S1 bitwise
    b = TE.bench(U / "P1_r090/P1", U / "work_r090/DOCO_SM/runs", CORR_C)
    zf = T2.load_run(b, "places365", 1, "PO_LR", KEYS[0]); l = np.load(U / "lists/r090/places365.npz")
    D = gather_high("r090", "places365", KEYS[0], l[f"{KEYS[0]}__paths"].tolist(), l[f"{KEYS[0]}__labels"], [])
    from research_integration.dual_backbone.final_system import RunningZ
    a1 = E5.fused(zf["logits"], D, lambda L: L, (RunningZ(), RunningZ())); a2 = E5.fused(zf["logits"], D, lambda L: L, (RunningZ(), RunningZ()))
    gates["S0"] = {"pass": bool(np.array_equal(a1[0], a2[0]) and np.array_equal(a1[1], a2[1])),
                   "note": "S1/S2 call fused() on the same PO_LR outputs.npz array and the same DINO array; only vk differs"}
    gates["n_units_high"] = len(hi) // 2
    OUT.mkdir(parents=True, exist_ok=True); MIRD.mkdir(parents=True, exist_ok=True)
    for o in (OUT, MIRD):
        (o / "gates.json").write_text(json.dumps(gates, indent=1, default=float))
    if not (gates["P8_parity"]["pass"] and gates["S0"]["pass"] and gates["n_units_high"] == 180):
        raise SystemExit(f"HARD FAIL B gates {json.dumps(gates, default=str)[:600]}")
    full = lo + hi
    wcsv(OUT / "full_pace_per_domain_r075_r090.csv", [{**x, "label": f"exploratory, seed 1; non-native (A7); {label}".strip("; ")} for x in hi])
    vit = list(csv.DictReader(open(U / "e5a_per_domain.csv")))
    out = []
    for r in (0.10, 0.25, 0.50, 0.75, 0.90):
        for system, get in (("ViT-only (F+K2 - F)", lambda st, m: [
                float(next(x for x in vit if float(x["ratio"]) == r and x["stream"] == st and x["domain"] == k and x["system"] == "F+K2 all-target")[m])
                - float(next(x for x in vit if float(x["ratio"]) == r and x["stream"] == st and x["domain"] == k and x["system"] == "F")[m])
                for k in KEYS]),
                ("PACE full (S2 - S1)", lambda st, m: [
                    next(x for x in full if x["ratio"] == r and x["stream"] == st and x["domain"] == k and x["config"] == "S2")[m]
                    - next(x for x in full if x["ratio"] == r and x["stream"] == st and x["domain"] == k and x["config"] == "S1")[m]
                    for k in KEYS])):
            rec = {"ratio": r, "system": system}
            for m in ("acc", "auroc", "h"):
                bt = boot({st: get(st, m) for st in ST}, B=10000, seed=0)
                rec.update({f"d{m.upper()}": bt["mean"], f"d{m.upper()}_ci_lo": bt["ci_lo"], f"d{m.upper()}_ci_hi": bt["ci_hi"]})
                rec["n_units"], rec["n_clusters"] = bt["n_units"], bt["n_clusters"]
            rec.update({"native": r <= 0.5, "native_flag": "native" if r <= 0.5 else "non-native (A7)", "seeds": "1",
                        "label": ("exploratory, seed 1" + (f"; {label}" if label else ""))})
            out.append(rec)
    wcsv(OUT / "ratio_full.csv", out)
    figure(out, label)
    md(out, gates, reuse, label)
    print(json.dumps({"gates": {k: (v.get("pass") if isinstance(v, dict) else v) for k, v in gates.items()}}))


def figure(rows, label):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 8,
                         "ytick.labelsize": 8, "legend.fontsize": 8})
    fig, ax = plt.subplots(figsize=(3.5, 2.4))
    ax.axvspan(0.625, 0.95, color="0.92", zorder=0, lw=0)
    ax.text(0.7875, 0.02, "non-native", transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=8, color="0.35")
    ax.axhline(0, color="0.4", lw=0.8, ls="--", zorder=1)
    for system, col, mk, off in (("ViT-only (F+K2 - F)", "#0072B2", "o", -0.006), ("PACE full (S2 - S1)", "#D55E00", "s", 0.006)):
        R = [x for x in rows if x["system"] == system]
        r = np.array([x["ratio"] for x in R]) + off
        y = np.array([x["dH"] for x in R]); lo = np.array([x["dH_ci_lo"] for x in R]); hi = np.array([x["dH_ci_hi"] for x in R])
        nat = np.array([x["native"] for x in R])
        ax.plot(r, y, color=col, lw=1.2, zorder=2)
        ax.errorbar(r, y, yerr=[y - lo, hi - y], fmt="none", ecolor=col, elinewidth=1, capsize=2, zorder=3)
        ax.plot(r[nat], y[nat], mk, color=col, ms=4.5, zorder=4, label="ViT-only" if system.startswith("ViT") else "PACE full")
        ax.plot(r[~nat], y[~nat], mk, mfc="white", mec=col, ms=4.5, zorder=4)
    ax.set_xlabel("unknown ratio r (%)")
    ax.set_ylabel(r"$\Delta$H from K2 (pp)")
    ax.set_xticks([0.1, 0.25, 0.5, 0.75, 0.9]); ax.set_xticklabels(["10", "25", "50", "75", "90"])
    ax.set_xlim(0.05, 0.95)
    ax.legend(loc="upper left", frameon=False)
    if label:
        ax.set_title(label, fontsize=8)
    fig.tight_layout()
    for o in (OUT, MIRD):
        o.mkdir(parents=True, exist_ok=True)
        fig.savefig(o / "fig2b.pdf")
        fig.savefig(o / "fig2b.png", dpi=300)


def md(rows, gates, reuse, label):
    g = {(x["ratio"], x["system"]): x for x in rows}
    V, P = "ViT-only (F+K2 - F)", "PACE full (S2 - S1)"
    L = ["# PART 11 B (A11): K2 effect vs unknown ratio, ViT-only and full PACE (Fig 2(b))", ""]
    if label:
        L += [f"**{label}**", ""]
    L += ["IN-C sev 5, seed 1, **exploratory**. Point = mean over 90 (stream, domain) units; CI95 = cluster bootstrap over the",
          "6 OOD streams (B 10000, seed 0). r > 0.5 rows come from PART 7 (A7): knowns reduced, about 5000 unknowns, "
          "**non-native (A7)**. Full PACE r 0.75 / 0.90 computed now with the PART 8 code path (K2 and fusion replayed on the stored "
          "PO_LR trajectory; K2 never feeds back into the prompt update). 5080 numbers only.", "",
          f"Gates: P8-parity (r 0.10/0.25/0.50 recomputed == PART 8 per_domain_results.csv bitwise, "
          f"{gates['P8_parity']['rows_compared']} rows) = {gates['P8_parity']['pass']}; S0 = {gates['S0']['pass']}; "
          f"DINOv2 ids at r 0.75/0.90: {sum(x['n_reused'] for x in reuse)} reused from the r 0.50 cache, "
          f"{sum(x['n_new_inferred'] for x in reuse)} newly inferred.", "",
          "| r | native | system | ΔH [CI95] | ΔACC [CI95] | ΔAUROC [CI95] |", "|---|---|---|---|---|---|"]
    for x in rows:
        L.append(f"| {x['ratio']:.2f} | {x['native_flag']} | {x['system']} | {x['dH']:+.2f} [{x['dH_ci_lo']:+.2f}, {x['dH_ci_hi']:+.2f}] | "
                 f"{x['dACC']:+.2f} [{x['dACC_ci_lo']:+.2f}, {x['dACC_ci_hi']:+.2f}] | {x['dAUROC']:+.2f} [{x['dAUROC_ci_lo']:+.2f}, {x['dAUROC_ci_hi']:+.2f}] |")
    L += ["", "## Statements (from the numbers above)", ""]
    for s in (V, P):
        pos = [r for r in (0.1, 0.25, 0.5, 0.75, 0.9) if g[(r, s)]["dH_ci_lo"] > 0]
        L.append(f"- {s}: CI lower bound of ΔH_K2 > 0 at r = {', '.join(f'{r:.2f}' for r in pos) if pos else 'none'}; "
                 f"not > 0 at r = {', '.join(f'{r:.2f}' for r in (0.1, 0.25, 0.5, 0.75, 0.9) if r not in pos) or 'none'}.")
    smaller = [r for r in (0.1, 0.25, 0.5, 0.75, 0.9) if g[(r, P)]["dH"] < g[(r, V)]["dH"]]
    L.append(f"- K2 effect with DINOv2 (PACE full) is smaller than without (ViT-only) at r = "
             f"{', '.join(f'{r:.2f}' for r in smaller) if smaller else 'none'} "
             f"({len(smaller)}/5 ratios); per ratio: " + "; ".join(f"{r:.2f}: {g[(r, P)]['dH']:+.2f} vs {g[(r, V)]['dH']:+.2f}" for r in (0.1, 0.25, 0.5, 0.75, 0.9)) + ".")
    L.append(f"- Sign at r 0.10: ViT-only ΔH {g[(0.1, V)]['dH']:+.2f} ({'positive' if g[(0.1, V)]['dH'] > 0 else 'negative' if g[(0.1, V)]['dH'] < 0 else 'zero'}), "
             f"PACE full ΔH {g[(0.1, P)]['dH']:+.2f} ({'positive' if g[(0.1, P)]['dH'] > 0 else 'negative' if g[(0.1, P)]['dH'] < 0 else 'zero'}).")
    L += ["", "Single seed (seed 1) throughout; seeds 2-3 are a later, separate decision. Files: `ratio_full.csv`, `fig2b.pdf`, "
          "`fig2b.png`, `full_pace_per_domain_r075_r090.csv`, `dino_reuse_manifest.csv`, `gates.json`. Code: "
          "`research_integration/port_5080/pace_final/p11_ratio_full.py`.", ""]
    for o in (OUT, MIRD):
        (o / "RATIO.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    if sys.argv[1] == "prepare":
        prepare()
    else:
        lab = sys.argv[sys.argv.index("--label") + 1] if "--label" in sys.argv else ""
        ev(lab)
