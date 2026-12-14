"""PART 20 X13 (CPU, exploratory): the exact PACE fusion (tables_part2: class = mean log-softmax, score = RunningZ(score ViT)
+ RunningZ(lse DINO), EMA 0.99, previous batches) on the PART 10 native logits of OSTTA, EATA-UniEnt and DOCO, with the
DINOv2-L lc cache used by PACE. Cells per method: M, M+DINO, M+K2, M+K2+DINO; native score and energy.
K2 = posthoc.K2G with the PART 10 primary (A0-matched) source moments, as in PART 10.
Sample order: the DINO cache follows the P1 list (= native order of RNG_SEED 1). Seed 1 is used as is (labels must match);
seeds 2-3 are re-ordered through the stored native `order` (dataset index) of seed 1 -> cache position; the labels after
re-ordering must match, else that (method, seed, stream) is BLOCKED.
Gate: this fusion function fed with DOCO+P1 (A0) logits == 01_main M4 per domain (<= 1e-9).
  python -B -m research_integration.port_5080.pace_final.part20_x13
"""
from __future__ import annotations

import csv
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from research_integration.port_5080.pace_final import part20_k2x as X
from research_integration.port_5080.pace_final import posthoc as PH
from research_integration.strong_method.diag import final_tables_k2 as FK
from research_integration.port_5080.k2_plugin.analyze import neg_ent  # PART 10: native score == -entropy (G-score)

OUT = X.MIR / "27_baseline_dino"
K2P = Path(os.environ.get("K2P_ROOT", str(Path(os.environ["VRDD_5080_ROOT"]) / "K2_PLUGIN")))
PST = {"places365": "places365", "textures": "textures", "inaturalist": "inaturalist", "sun": "sun", "ssb_hard": "ssb-hard", "ninco": "ninco_ood_classes"}
TIERS = (("imagenet_c", 1), ("imagenet_c", 2), ("imagenet_c", 3), ("laion_c", 1))
METHODS = ("ostta", "eataunient", "doco")


def fuse_pace(Lv, sv, Ld, zz):
    """tables_part2 fusion with an explicit ViT score sv (energy -> identical to tables_part2)."""
    return (X.logsm(Lv) + X.logsm(Ld)) / 2, zz[0](sv) + zz[1](X.lse(Ld))


def gate():
    """fuse_pace on DOCO+P1 logits (A0) == 01_main M4 per domain, all IN-C / LAION streams and seeds."""
    ref = {}
    with open(X.MIR / "01_main/main_results_per_domain.csv") as f:
        for r in csv.DictReader(f):
            if r["arm"] == "M4":
                ref[(r["benchmark"], r["ood"], int(r["seed"]), int(r["domain_position"]))] = float(r["H"])
    worst, n = 0.0, 0
    for bn in ("imagenet_c", "laion_c"):
        for st in X.ST:
            for sd in (1, 2, 3):
                zz = (X.RunningZ(), X.RunningZ())
                for di, k in enumerate(X.keys(bn)):
                    d = X.load(bn, st, sd, k, ("L0", "Ld"))
                    c, s = fuse_pace(d["L0"], X.lse(d["L0"]), d["Ld"], zz)
                    worst = max(worst, abs(X.met(c, s, d["y"])["h"] - ref[(bn, st, sd, di)])); n += 1
    return {"max_abs_dH_vs_M4": worst, "n_domains": n, "pass": worst <= 1e-9 and n == 3 * 6 * (15 + 6)}


def worker(job):
    m, bn, sd, st = job
    corr = X.BENCH[bn]["corr"]
    d = K2P / "runs" / bn / m / f"s{sd}" / PST[st]
    d1 = K2P / "runs" / bn / m / "s1" / PST[st]
    if not (d / "STREAM.json").is_file():
        return [], f"{m} {bn} s{sd} {st}: no run"
    sm = np.load(K2P / "source_moments.npz")
    PH.MU_SRC, PH.SD_SRC = sm["mu_A0"], sm["sd_A0"]
    K, KD = PH.K2G(), PH.K2G()
    Z = {c: (X.RunningZ(), X.RunningZ()) for c in ("M+DINO|native", "M+DINO|energy", "M+K2+DINO|native", "M+K2+DINO|energy")}
    rows = []
    try:
        for i, c in enumerate(corr):
            k = f"{i:02d}_{c}"
            z = np.load(d / f"{k}.npz"); L, sn, y = z["logits"], z["score_native"], z["labels"]
            zd = np.load(X.BENCH[bn]["dino"] / st / f"{k}.npz"); Ld, yd = zd["logits"], zd["labels"]
            if sd != 1:
                o1 = np.load(d1 / f"{k}.npz")["order"]; o = z["order"]
                if len(o1) != len(yd) or len(o) != len(y):
                    return [], f"{m} {bn} s{sd} {st} {k}: order missing"
                pos = {int(v): j for j, v in enumerate(o1)}
                if not all(int(v) in pos for v in o):
                    return [], f"{m} {bn} s{sd} {st} {k}: sample set differs from seed 1"
                idx = np.array([pos[int(v)] for v in o]); Ld, yd = Ld[idx], yd[idx]
            if not np.array_equal(y, yd):
                return [], f"{m} {bn} s{sd} {st} {k}: labels differ after alignment"
            f = PH.feat(L); V = PH.to_logit(K(f)); VD = PH.to_logit(KD(f))
            base = {"method": m, "benchmark": bn, "seed": sd, "stream": st, "group": X.group(st), "domain_index": i, "domain": c}
            cells = {("M", "native"): (X.logsm(L), sn), ("M", "energy"): (X.logsm(L), X.lse(L)),
                     ("M+K2", "native"): (X.logsm(V), neg_ent(V)), ("M+K2", "energy"): (X.logsm(V), X.lse(V))}
            cells[("M+DINO", "native")] = fuse_pace(L, sn, Ld, Z["M+DINO|native"])
            cells[("M+DINO", "energy")] = fuse_pace(L, X.lse(L), Ld, Z["M+DINO|energy"])
            cells[("M+K2+DINO", "native")] = fuse_pace(VD, neg_ent(VD), Ld, Z["M+K2+DINO|native"])
            cells[("M+K2+DINO", "energy")] = fuse_pace(VD, X.lse(VD), Ld, Z["M+K2+DINO|energy"])
            for (cell, sc), (cc, ss) in cells.items():
                rows.append({**base, "cell": cell, "score": sc, **X.met(cc, ss, y)})
    finally:
        PH.MU_SRC, PH.SD_SRC = FK.MU_SRC, FK.SD_SRC
    return rows, None


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    g = gate()
    jobs = [(m, bn, sd, st) for m in METHODS for bn, sd in TIERS for st in X.ST]
    rows, miss = [], []
    with ProcessPoolExecutor(8) as ex:
        for rr, why in ex.map(worker, jobs):
            rows += rr; miss += [why] if why else []
    X.wcsv(OUT / "X13_per_domain.csv", rows)
    U = {}
    for r in rows:
        U.setdefault((r["method"], r["benchmark"], r["cell"], r["score"], r["stream"], r["seed"]), []).append(r)
    summ, res = [], {"gate": g, "missing": miss, "commit": X.git_head()}
    L = ["# X13: fusi DINOv2 PACE pada baseline eksternal (eksploratif)", "",
         f"Gate fusi (A0 logit → M4): max |ΔH| = {g['max_abs_dH_vs_M4']:.2e} atas {g['n_domains']} domain → {'PASS' if g['pass'] else 'FAIL'}.",
         "IN-C: seed 1-3 (5 stream konfirmatori); LAION-C: seed 1 (tier B2 PART 10).", f"BLOCKED/hilang: {len(miss)}", ""]
    for bn in ("imagenet_c", "laion_c"):
        conf = X.CONF[bn]
        for m in METHODS:
            seeds = sorted({r["seed"] for r in rows if r["method"] == m and r["benchmark"] == bn})
            sts = [s for s in conf if all((m, bn, "M", "energy", s, sd) in U for sd in seeds)]
            if not sts:
                continue
            L += [f"## {bn} — {m} (seed {seeds}, {len(sts)} stream)", "", "| sel | skor | ACC | AUROC | H |", "|---|---|---|---|---|"]
            for cell in ("M", "M+DINO", "M+K2", "M+K2+DINO"):
                for sc in ("native", "energy"):
                    rec = {"method": m, "benchmark": bn, "cell": cell, "score": sc, "seeds": str(seeds), "n_streams": len(sts)}
                    for q in ("acc", "auroc", "h"):
                        rec[q] = float(np.mean([np.mean([x[q] for x in U[(m, bn, cell, sc, s, sd)]]) for s in sts for sd in seeds]))
                    summ.append(rec)
                    L.append(f"| {cell} | {sc} | {rec['acc']:.2f} | {rec['auroc']:.2f} | {rec['h']:.2f} |")
            for sc in ("native", "energy"):
                cl = {s: [np.mean([x["h"] for x in U[(m, bn, "M+K2+DINO", sc, s, sd)]]) - np.mean([x["h"] for x in U[(m, bn, "M+DINO", sc, s, sd)]]) for sd in seeds] for s in sts}
                b = X.boot(cl); res[f"X13-R1|{bn}|{m}|{sc}"] = b
                L.append(f"\nX13-R1 ({sc}): M+K2+DINO − M+DINO ΔH = {X.fmt(b)}, menang {b['wins']}/{b['n_units']}")
            L.append("")
    X.wcsv(OUT / "X13_summary.csv", summ)
    (OUT / "X13_rules.json").write_text(json.dumps(res, indent=1))
    (OUT / "TABLE_X13.md").write_text("\n".join(L) + "\n")
    print(json.dumps({"gate": g, "n_missing": len(miss)}, indent=1))


if __name__ == "__main__":
    main()
