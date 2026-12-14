"""PART 20 X6 (CPU replay): unknown ratio, IN-C, seeds 1-3, r in {0.10, 0.25, 0.50, 0.75, 0.90} (A7, non-native, for r > 0.5).
Arms: DOCO+P1, F, F+K2 all-target, F+K2 routed-known (tier2_eval.e5_stream definitions), S1 = F+DINOv2, S2 = PACE (e5a_full_pace.fused).
Same functions as seed 1 (PART 7 / 8 / 11); only the seed changes. DINOv2 logits are reused: the sample lists are those of seed 1.
Gates: list sha256 = P1 manifest of seed 1; seed 1 rows = the published seed-1 CSVs exactly; r 0.50 = 01_main (3 seeds) exactly;
harness gates = 15/15 domains COMPLETE. CI = cluster bootstrap over streams of stream-seed means; X6-R1 uses the 5 confirmatory
streams (Places365 = dev, PREREG §2), the 6-stream value is shown next to it because the seed-1 figure used 6.
  python -B -m research_integration.port_5080.pace_final.part20_ck x6        (X6_RATIOS=0.1,0.5 X6_OUT=<dir>: partial test run)
"""
from __future__ import annotations

import csv
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from research_integration.dual_backbone.final_system import RunningZ, logsm, lse
from research_integration.port_5080 import tables_part2 as T2
from research_integration.port_5080.pace_final import e5a_full_pace as E5
from research_integration.port_5080.pace_final import p11_ratio_full as P11
from research_integration.port_5080.pace_final import part20_k2x as X
from research_integration.port_5080.pace_final import tier2_eval as TE
from research_integration.port_5080.pace_final.posthoc import K2G, feat, to_logit

U, KEYS = E5.U, E5.KEYS
RK = {0.10: "r010", 0.25: "r025", 0.50: None, 0.75: "r075", 0.90: "r090"}
OUT = Path(os.environ.get("X6_OUT", X.MIR / "22_ratio_seeds"))
SYS = ("DOCO", "F", "F+K2 all-target", "F+K2 routed-known", "S1", "S2")
LAB = {"DOCO": "DOCO+P1", "S1": "F+DINOv2 (S1)", "S2": "PACE (S2)"}
CON = (("F+K2 all-target", "F+K2 routed-known"), ("F+K2 all-target", "F"), ("S2", "S1"), ("F", "DOCO"), ("S2", "DOCO"))
Q = ("acc", "auroc", "h")


def bench(rk):
    if rk is None:
        return T2.BENCH["imagenet_c"]
    b = TE.bench(U / f"P1_{rk}/P1", U / f"work_{rk}/DOCO_SM/runs", TE.CORR_C)
    b["tags"] = {1: "main", 2: "seed2", 3: "seed3"}
    return b


def dino(rk, st, k, l, note):
    if rk is None:
        z = np.load(E5.DB0 / st / f"{k}.npz")
        return z["logits"], z["labels"]
    g = E5.gather if rk in E5.RK else P11.gather_high
    return g(rk, st, k, l[f"{k}__paths"].tolist(), l[f"{k}__labels"], note), l[f"{k}__labels"]


def worker(job):
    r, st, sd = job
    rk, b = RK[r], bench(RK[r])
    l = None
    if rk:
        lp = U / "lists" / rk / f"{st}.npz"
        if E5.sha(lp) != json.loads((U / f"P1_{rk}" / f"P1_5080_MANIFEST_{st}.json").read_text())["lists_sha256"]:
            raise SystemExit(f"HARD FAIL {rk} {st}: list sha256")
        l = np.load(lp)
    ka, kr, Z = K2G(), K2G(), {c: (RunningZ(), RunningZ()) for c in ("S1", "S2")}
    rows, note = [], []
    for i, k in enumerate(KEYS):
        za, zf = T2.load_a0(b, st, sd, k), T2.load_run(b, st, sd, "PO_LR", k)
        if za is None or zf is None:
            raise FileNotFoundError(f"X6 r{r} {st} s{sd} {k}")
        D, yd = dino(rk, st, k, l, note)
        y = zf["labels"]
        assert np.array_equal(za["labels"], y) and np.array_equal(yd, y), (r, st, sd, k)
        kn, nb, u1 = y >= 0, len(y) // 64, zf["used"].astype(bool)
        L0, V = za["logits"].astype(np.float32), zf["logits"]
        L1 = V.astype(np.float32)
        f1, n0 = feat(L1), len(kr.n_used)
        Ka = to_logit(ka(f1)); Kr = to_logit(kr(f1, list(u1.reshape(nb, 64))))
        neff = float(np.mean(kr.n_used[n0:])) if len(kr.n_used) > n0 else float("nan")
        res = {"DOCO": (logsm(L0), lse(L0)), "F": (logsm(L1), lse(L1)), "F+K2 all-target": (logsm(Ka), lse(Ka)), "F+K2 routed-known": (logsm(Kr), lse(Kr)),
               "S1": E5.fused(V, D, lambda a: a, Z["S1"]), "S2": E5.fused(V, D, lambda a: Ka, Z["S2"])}
        for s, (c, sc) in res.items():
            rows.append({"ratio": r, "native": r <= 0.5, "stream": st, "seed": sd, "domain_index": i, "domain": k, "system": s, "n_known": int(kn.sum()),
                         "n_unknown": int((~kn).sum()), **TE.safe_metr(c, sc, y, kn), "k2_routed_n_eff": neff if s == "F+K2 routed-known" else ""})
    return rows


def rd(p):
    with open(p) as f:
        return list(csv.DictReader(f))


def gates(rows):
    g, M = {}, {(x["ratio"], x["stream"], x["seed"], x["domain"], x["system"]): x for x in rows}
    ref = [(float(x["ratio"]), x["stream"], 1, x["domain"], x["system"], x) for x in rd(U / "e5a_per_domain.csv")]
    for p in (U / "full_pace/per_domain_results.csv", P11.OUT / "full_pace_per_domain_r075_r090.csv"):
        ref += [(float(x["ratio"]), x["stream"], 1, x["domain"], x["config"], x) for x in rd(p)]
    d = [abs(M[k[:5]][q] - float(k[5][q])) for k in ref if k[:5] in M for q in Q]
    want = 3 * sum(1 for k in M if k[2] == 1)
    g["seed1_equals_published"] = {"values": len(d), "expected": want, "max_abs_diff": max(d), "pass": len(d) == want and max(d) == 0}
    A = {"M1": "DOCO", "M2": "F+K2 all-target", "M5": "S2"}
    d = [abs(M[(0.5, x["ood"], int(x["seed"]), KEYS[int(x["domain_position"])], A[x["arm"]])][q] - float(x[c]))
         for x in rd(X.MIR / "01_main/main_results_per_domain.csv") if x["benchmark"] == "imagenet_c" and x["arm"] in A for q, c in zip(Q, ("ACC", "AUROC", "H"))]
    g["r050_equals_01_main"] = {"values": len(d), "expected": 3 * 3 * 6 * 3 * 15, "max_abs_diff": max(d), "pass": len(d) == 2430 and max(d) == 0}
    return g


def figure(con, ratios):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8})
    fig, ax = plt.subplots(figsize=(3.5, 2.4))
    ax.axvspan(0.625, 0.95, color="0.92", zorder=0, lw=0)
    ax.text(0.7875, 0.02, "non-native", transform=ax.get_xaxis_transform(), ha="center", va="bottom", color="0.35")
    ax.axhline(0, color="0.4", lw=0.8, ls="--", zorder=1)
    for (a, b), lab, col, mk, off in ((("F+K2 all-target", "F"), "ViT-only", "#0072B2", "o", -0.006), (("S2", "S1"), "PACE full", "#D55E00", "s", 0.006)):
        R = [con[(r, a, b, "h", 5)] for r in ratios]
        r = np.array(ratios) + off; y = np.array([x["mean"] for x in R]); nat = np.array(ratios) <= 0.5
        ax.plot(r, y, color=col, lw=1.2, zorder=2)
        ax.errorbar(r, y, yerr=[y - [x["ci_lo"] for x in R], np.array([x["ci_hi"] for x in R]) - y], fmt="none", ecolor=col, elinewidth=1, capsize=2, zorder=3)
        ax.plot(r[nat], y[nat], mk, color=col, ms=4.5, zorder=4, label=lab)
        ax.plot(r[~nat], y[~nat], mk, mfc="white", mec=col, ms=4.5, zorder=4)
    ax.set_xlabel("unknown ratio r (%)"); ax.set_ylabel(r"$\Delta$H from K2 (pp)")
    ax.set_xticks(ratios); ax.set_xticklabels([f"{100 * r:.0f}" for r in ratios]); ax.set_xlim(0.05, 0.95)
    ax.margins(y=0.15); ax.legend(loc="best", frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "fig_ratio_3seeds.pdf"); fig.savefig(OUT / "fig_ratio_3seeds.png", dpi=300)


def main():
    ratios = [float(x) for x in os.environ.get("X6_RATIOS", "0.1,0.25,0.5,0.75,0.9").split(",")]
    jobs = [(r, st, sd) for r in ratios for st in X.ST for sd in (1, 2, 3)]
    with ProcessPoolExecutor(8) as ex:
        rows = [x for rr in ex.map(worker, jobs) for x in rr]
    OUT.mkdir(parents=True, exist_ok=True)
    g = gates(rows)
    (OUT / "X6_gates.json").write_text(json.dumps(g, indent=1, default=float))
    if not all(v["pass"] for v in g.values()):
        raise SystemExit(f"HARD FAIL X6 gates {g}")
    X.wcsv(OUT / "X6_per_domain.csv", rows)
    acc = {}
    for x in rows:
        for q in Q:
            acc.setdefault((x["ratio"], x["system"], q), {}).setdefault((x["stream"], x["seed"]), []).append(x[q])
    acc = {k: {u: float(np.mean(v)) for u, v in d.items()} for k, d in acc.items()}
    S = {5: X.CONF["imagenet_c"], 6: X.ST}
    mean, con, out = {}, {}, []
    for r in ratios:
        for ns, sts in S.items():
            for s in SYS:
                for q in Q:
                    mean[(r, s, q, ns)] = float(np.mean([v for (st, _), v in acc[(r, s, q)].items() if st in sts]))
            for a, b in CON:
                for q in Q:
                    bt = X.boot({st: [acc[(r, a, q)][(st, sd)] - acc[(r, b, q)][(st, sd)] for sd in (1, 2, 3)] for st in sts})
                    con[(r, a, b, q, ns)] = bt
                    out.append({"ratio": r, "native": r <= 0.5, "contrast": f"{LAB.get(a, a)} - {LAB.get(b, b)}", "metric": q.upper(), "streams": ns, **bt})
    X.wcsv(OUT / "X6_contrasts.csv", out)
    X.wcsv(OUT / "X6_means.csv", [{"ratio": r, "system": LAB.get(s, s), "streams": ns, **{q.upper(): mean[(r, s, q, ns)] for q in Q}} for r in ratios for s in SYS for ns in S])
    a, b = CON[0]
    rule = {f"{r:.2f}": {"mean": con[(r, a, b, "h", 5)]["mean"], "ci_lo": con[(r, a, b, "h", 5)]["ci_lo"], "pass": con[(r, a, b, "h", 5)]["ci_lo"] > 0} for r in ratios if r <= 0.5}
    res = {"commit": X.git_head(), "ratios": ratios, "X6-R1": {"per_ratio": rule, "pass": len(rule) == 3 and all(v["pass"] for v in rule.values())}}
    (OUT / "X6_rules.json").write_text(json.dumps(res, indent=1, default=lambda o: o.item()))
    T = ["# X6: rasio unknown, IN-C, seed 1-3", "",
         "Rata-rata atas 5 stream konfirmatori (Places365 = dev) × 3 seed. CI = cluster bootstrap atas stream (B 10000, seed 0); menang = unit stream × seed.",
         "r > 0,50: known dikurangi (A7), **tidak native**. Seed 1 = angka yang sudah terbit; seed 2-3 baru.", "",
         "Gate: " + "; ".join(f"{k} {'PASS' if v['pass'] else 'FAIL'} ({v['values']} nilai, selisih maks {v['max_abs_diff']:.1g})" for k, v in g.items()) + ".", "",
         "## Rata-rata", "", "| r | sistem | ACC | AUROC | H |", "|---|---|---|---|---|"]
    T += [f"| {r:.2f} | {LAB.get(s, s)} | " + " | ".join(f"{mean[(r, s, q, 5)]:.2f}" for q in Q) + " |" for r in ratios for s in SYS]
    T += ["", "## Selisih", "", "| r | kontras | ΔACC [CI] | ΔAUROC [CI] | ΔH [CI] | menang ΔH | ΔH 6 stream [CI] |", "|---|---|---|---|---|---|---|"]
    for r in ratios:
        for a, b in CON:
            c = [con[(r, a, b, q, 5)] for q in Q]
            T.append(f"| {r:.2f} | {LAB.get(a, a)} − {LAB.get(b, b)} | " + " | ".join(X.fmt(x) for x in c) + f" | {c[2]['wins']}/{c[2]['n_units']} | {X.fmt(con[(r, a, b, 'h', 6)])} |")
    T += ["", "## X6-R1 (deskriptif-kuat): all-target − routed-known, CI bawah ΔH > 0 di setiap r ≤ 0,50", ""]
    T += [f"- r {r}: {v['mean']:+.2f}, CI bawah {v['ci_lo']:+.2f} → {'lolos' if v['pass'] else '**tidak lolos**'}" for r, v in rule.items()]
    T += ["", f"**X6-R1: {'LOLOS' if res['X6-R1']['pass'] else 'TIDAK LOLOS' if len(rule) == 3 else 'BELUM LENGKAP'}**", ""]
    (OUT / "TABLE_RATIO_SEEDS.md").write_text("\n".join(T))
    figure(con, ratios)
    print(json.dumps(res, indent=1, default=lambda o: o.item()))


if __name__ == "__main__":
    main()
