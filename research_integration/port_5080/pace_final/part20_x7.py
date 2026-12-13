"""PART 20 X7 (CPU): calibration populations P0-P7 (definitions and RNG of posthoc.py E4) on the held-out LAION-C int 1
PO_LR logits of SM15 stage 2, seeds 1-3. X7-R1 (confirmatory): dH = H(P1) - H(P2) > 0, CI lower > 0 (cluster bootstrap over
the 6 streams, 18 stream x seed units) and >= 24/36 stream x domain units (seed mean) winning (PREREG C.7), Holm.
  python -B -m research_integration.port_5080.pace_final.part20_x7
"""
from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from research_integration.port_5080.pace_final import part20_k2x as X

OUT = X.MIR / "23_laion_i1_population"
BN = "laion_c_i1"
POPS = ("P0", "P1", "P2", "P3", "P4", "P5", "P6", "P7")


def worker(job):
    st, sd = job
    b = X.BENCH[BN]; keys = X.keys(BN); sidx = X.ST.index(st)
    q = float(np.mean([X.T2.load_run(b, st, sd, "PO_LR", k)["used"].mean() for k in keys]))
    rng4, rng5 = np.random.default_rng(1000 * sd + sidx), np.random.default_rng(1000 * sd + sidx + 500)  # posthoc.run_stream
    K = {p: X.PH.K2G() for p in POPS[1:]}
    rows = []
    for di, k in enumerate(keys):
        d = X.load(BN, st, sd, k, ("L1",))
        y = d["y"]; kn = y >= 0; nb = len(y) // 64; L1 = d["L1"]; f1 = X.feat(L1)
        u1 = d["used1"].reshape(nb, 64)
        masks = {"P2": list(u1), "P3": list(~u1), "P6": list(kn.reshape(nb, 64)), "P7": list((~kn).reshape(nb, 64))}
        m4 = []
        for j in range(nb):
            m = np.zeros(64, bool); m[rng4.choice(64, int(u1[j].sum()), replace=False)] = True; m4.append(m)
        masks["P4"] = m4
        masks["P5"] = list(rng5.random((nb, 64)) < q)
        base = {"benchmark": BN, "stream": st, "group": X.group(st), "seed": sd, "domain_index": di, "domain": k[3:]}
        rows.append({**base, "arm": "P0", **X.met(X.logsm(L1), X.lse(L1), y), "n_eff": float("nan"), "fallback_batches": 0, "contamination": float("nan")})
        Kp = X.to_logit(K["P1"](f1))
        rows.append({**base, "arm": "P1", **X.met(X.logsm(Kp), X.lse(Kp), y), "n_eff": 64.0, "fallback_batches": 0, "contamination": float((~kn).mean())})
        for p in ("P2", "P3", "P4", "P5", "P6", "P7"):
            n0, fb0 = len(K[p].n_used), K[p].fallback
            Kp = X.to_logit(K[p](f1, masks[p])); mk = np.concatenate(masks[p])
            rows.append({**base, "arm": p, **X.met(X.logsm(Kp), X.lse(Kp), y), "n_eff": float(np.mean(K[p].n_used[n0:])),
                         "fallback_batches": K[p].fallback - fb0, "contamination": float((~kn[mk]).mean()) if mk.any() else float("nan")})
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [(st, sd) for st in X.ST for sd in (1, 2, 3)]
    rows = []
    with ProcessPoolExecutor(8) as ex:
        for rr in ex.map(worker, jobs):
            rows += rr
    X.wcsv(OUT / "X7_per_domain.csv", rows)
    U = {}
    for r in rows:
        U.setdefault((r["arm"], r["stream"], r["seed"]), []).append(r)
    summ = []
    for g, sts in (("all", X.ST), ("near", list(X.NEAR)), ("far", list(X.FAR))):
        for p in POPS:
            rec = {"group": g, "arm": p}
            for m in ("acc", "auroc", "h", "n_eff", "contamination"):
                rec[m] = float(np.nanmean([np.mean([q[m] for q in U[(p, s, sd)]]) for s in sts for sd in (1, 2, 3)]))
            for m in ("acc", "auroc", "h"):
                cl = {s: [np.mean([q[m] for q in U[(p, s, sd)]]) - np.mean([q[m] for q in U[("P0", s, sd)]]) for sd in (1, 2, 3)] for s in sts}
                b = X.boot(cl); rec.update({f"d{m}_vs_P0": b["mean"], f"d{m}_vs_P0_lo": b["ci_lo"], f"d{m}_vs_P0_hi": b["ci_hi"], f"d{m}_vs_P0_wins": b["wins"]})
            summ.append(rec)
    X.wcsv(OUT / "X7_summary.csv", summ)
    # X7-R1
    cl = {s: [np.mean([q["h"] for q in U[("P1", s, sd)]]) - np.mean([q["h"] for q in U[("P2", s, sd)]]) for sd in (1, 2, 3)] for s in X.ST}
    b = X.boot(cl)
    dom = {}
    for r in rows:
        if r["arm"] in ("P1", "P2"):
            dom.setdefault((r["stream"], r["domain_index"]), {}).setdefault(r["arm"], []).append(r["h"])
    du = [np.mean(v["P1"]) - np.mean(v["P2"]) for v in dom.values()]
    wins36 = int(sum(x > 0 for x in du))
    res = {"X7-R1": {**b, "wins_stream_domain": wins36, "n_stream_domain": len(du),
                     "pass_conditions": b["mean"] > 0 and b["ci_lo"] > 0 and wins36 >= 24},
           "P1_minus_P2_acc_auroc": {m: X.boot({s: [np.mean([q[m] for q in U[("P1", s, sd)]]) - np.mean([q[m] for q in U[("P2", s, sd)]]) for sd in (1, 2, 3)] for s in X.ST}) for m in ("acc", "auroc")},
           "commit": X.git_head()}
    (OUT / "X7_rules.json").write_text(json.dumps(res, indent=1))
    L = ["# X7: populasi kalibrasi K2 pada LAION-C int 1 (held-out, SM15 stage 2), F = PO_LR, DINOv2 off, seed 1-3", "",
         "P0 F tanpa K2 | P1 all-target (PACE) | P2 routed-known | P3 routed-unknown | P4 acak ukuran P2 | P5 Bernoulli q | P6 true-known (ORACLE) | P7 true-unknown (ORACLE).", ""]
    for g in ("all", "near", "far"):
        L += [f"## {g}", "", "| arm | ACC | AUROC | H | ΔH vs P0 [CI] menang | n_eff | kontaminasi unknown |", "|---|---|---|---|---|---|---|"]
        for r in summ:
            if r["group"] == g:
                L.append(f"| {r['arm']} | {r['acc']:.2f} | {r['auroc']:.2f} | {r['h']:.2f} | {r['dh_vs_P0']:+.2f} [{r['dh_vs_P0_lo']:+.2f}, {r['dh_vs_P0_hi']:+.2f}] {r['dh_vs_P0_wins']}/{6 * 3 if g == 'all' else (6 if g == 'near' else 12)} | {r['n_eff']:.1f} | {r['contamination']:.3f} |")
        L.append("")
    r1 = res["X7-R1"]
    L += [f"**X7-R1**: P1 − P2 ΔH = {X.fmt(r1)} (p {r1['p']:.4f}), menang {r1['wins_stream_domain']}/{r1['n_stream_domain']} unit stream × domain "
          f"(stream × seed: {r1['wins']}/{r1['n_units']}); syarat rata-rata > 0, CI bawah > 0, ≥ 24/36: {'terpenuhi' if r1['pass_conditions'] else 'TIDAK terpenuhi'} (Holm di SUMMARY).",
          f"P1 − P2 ΔACC {X.fmt(res['P1_minus_P2_acc_auroc']['acc'])}, ΔAUROC {X.fmt(res['P1_minus_P2_acc_auroc']['auroc'])}."]
    (OUT / "TABLE_X7.md").write_text("\n".join(L) + "\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
