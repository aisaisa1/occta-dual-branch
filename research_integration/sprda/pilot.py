"""SPRDA dev pilot (PROTOCOL_SPRDA_PILOT.md, frozen). CPU replay over recorded 3060 PO_LR outputs: Places365-C and SSB-Hard
(dev only), seeds 1-3, 15 domains, arms B0 B1 B2 B3 B3P. Labels are read only for evaluation after scoring.
Writes research_integration/sprda/PILOT_RESULT.json and prints the report + pre-registered verdict.
  PYTHONIOENCODING=utf-8 python -B -m research_integration.sprda.pilot > research_integration/sprda/PILOT_REPORT.md
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from research_integration.sprda import sprda as S
from research_integration.strong_method.diag import final_tables_k2 as FT

REPO = Path(__file__).resolve().parents[2]
P1 = "E:/DOCO_PREPROCESSING/FULL_TABLE1_CLEAN/P1"
RUNS = "E:/DOCO_SM/runs"
TAGS = {1: "main", 2: "seed2", 3: "seed3"}
STREAMS = ["places365", "ssb_hard"]
DOCO_BATCH_S = 267.0 / 156  # measured DOCO per-batch time on the 3060 (FINAL_TABLES_VRDD.md)


def lse(z):
    m = z.max(1, keepdims=True); return (np.log(np.exp(z - m).sum(1, keepdims=True)) + m)[:, 0]


def auc(s, kn):
    return 100 * roc_auc_score(kn.astype(int), s)


def h(a, u):
    return 2 * a * u / (a + u)


def run(seed, st):
    doms = sorted(p.name for p in Path(f"{P1}/{st}/domains").iterdir())
    k2c, k2a = S.K2Feat(FT.MU_SRC, FT.SD_SRC), S.K2Feat(FT.MU_SRC, FT.SD_SRC)
    models = {a: S.SPRDA(a, FT.MU_SRC, FT.SD_SRC, FT.W, FT.B, seed=0) for a in S.ARMS}
    tsum = {a: 0.0 for a in S.ARMS}; nb_total = 0
    out = []
    for d in doms:
        y = np.load(f"{P1}/{st}/domains/{d}/samples.npz")["labels"]
        o1 = np.load(f"{RUNS}/{TAGS[seed]}/{st}/PO_LR/{d}/outputs.npz"); o2 = np.load(f"{RUNS}/{TAGS[seed]}/{st}/PO_LR_ALL/{d}/outputs.npz")
        assert np.array_equal(o1["labels"], y) and np.array_equal(o2["labels"], y)
        fc = (o1["logits"].astype(np.float64) - FT.B) @ FT.PINV.T; fa = (o2["logits"].astype(np.float64) - FT.B) @ FT.PINV.T
        used = o1["used"].astype(bool)
        n = len(y); f0 = np.empty_like(fc); fA = np.empty_like(fa); r1 = np.empty_like(fc)
        pre = {a: np.empty(n) for a in S.ARMS}; post = {a: np.empty(n) for a in S.ARMS}; fd = {a: np.empty_like(fc) for a in S.ARMS}
        for i in range(0, n, 64):
            sl = slice(i, i + 64)
            f0[sl] = k2c(fc[sl]); fA[sl] = k2a(fa[sl])
            x = f0[sl]; r1[sl] = (x - x.mean(0)) / (x.std(0) + 1e-6) * FT.SD_SRC + FT.MU_SRC   # R1 closed-form re-alignment
            for a, m in models.items():
                t0 = time.perf_counter()
                pre[a][sl], post[a][sl], fd[a][sl] = m.step(x, used[sl])
                tsum[a] += time.perf_counter() - t0
            nb_total += 1
        kn = y >= 0
        acc = 100 * float(((f0 @ FT.W.T + FT.B).argmax(1)[kn] == y[kn]).mean())
        row = {"domain": d, "acc": acc, "auc_R1": auc(lse(r1 @ FT.W.T + FT.B), kn), "auc_K2ALL": auc(lse(fA @ FT.W.T + FT.B), kn)}
        dA = fA - f0
        for a in S.ARMS:
            u = auc(pre[a], kn); row[f"auc_{a}"] = u; row[f"H_{a}"] = h(acc, u); row[f"auc_post_{a}"] = auc(post[a], kn)
            nr = np.linalg.norm(fd[a], axis=1) / np.linalg.norm(f0, axis=1)
            cs = (fd[a] * f0).sum(1) / (np.linalg.norm(fd[a], axis=1) * np.linalg.norm(f0, axis=1))
            row[f"normratio_k_{a}"] = float(nr[kn].mean()); row[f"normratio_u_{a}"] = float(nr[~kn].mean())
            row[f"cos_k_{a}"] = float(cs[kn].mean()); row[f"cos_u_{a}"] = float(cs[~kn].mean())
            dl = fd[a] - f0; nz = np.linalg.norm(dl, axis=1) > 1e-9
            row[f"cosALL_{a}"] = float(((dl[nz] * dA[nz]).sum(1) / (np.linalg.norm(dl[nz], axis=1) * np.linalg.norm(dA[nz], axis=1))).mean()) if nz.any() else 0.0
        out.append(row)
        print(f"progress {st} s{seed} {d}", file=sys.stderr, flush=True)
    timing = {a: 1000 * tsum[a] / nb_total for a in S.ARMS}
    return out, timing


def main():
    res = {}; timing = {}
    for st in STREAMS:
        for sd in (1, 2, 3):
            res[f"{st}|{sd}"], timing[f"{st}|{sd}"] = run(sd, st)
    (REPO / "research_integration/sprda/PILOT_RESULT.json").write_text(json.dumps({"rows": res, "timing_ms_per_batch": timing}, indent=1))
    P = print
    P("# SPRDA dev pilot (CPU replay, 3060 PO_LR outputs, seeds 1–3; PROTOCOL_SPRDA_PILOT.md)\n")
    summ = {}
    for st in STREAMS:
        P(f"## {st}\n\n| Arm | ACC | AUROC (pre) | H | ΔH vs B0 (per seed) | AUROC post | ‖f_d‖/‖f_0‖ known / unknown | cos(f_d,f_0) known / unknown | cos(Δ, Δ_ALL) |")
        P("|---|---|---|---|---|---|---|---|---|")
        for a in S.ARMS:
            g = lambda k: [np.mean([r[k] for r in res[f"{st}|{sd}"]]) for sd in (1, 2, 3)]  # noqa: E731
            H = g(f"H_{a}"); H0 = g("H_B0"); dH = [x - y for x, y in zip(H, H0)]
            summ[(st, a)] = {"H": float(np.mean(H)), "dH": float(np.mean(dH)), "dH_seeds": dH, "acc": float(np.mean(g("acc"))),
                             "auc": float(np.mean(g(f"auc_{a}")))}
            P(f"| {a} | {np.mean(g('acc')):.2f} | {np.mean(g(f'auc_{a}')):.2f} | {np.mean(H):.2f} | {np.mean(dH):+.2f} ({', '.join(f'{x:+.2f}' for x in dH)}) | "
              f"{np.mean(g(f'auc_post_{a}')):.2f} | {np.mean(g(f'normratio_k_{a}')):.3f} / {np.mean(g(f'normratio_u_{a}')):.3f} | "
              f"{np.mean(g(f'cos_k_{a}')):.4f} / {np.mean(g(f'cos_u_{a}')):.4f} | {np.mean(g(f'cosALL_{a}')):+.3f} |")
        gR = np.mean([np.mean([r["auc_R1"] for r in res[f"{st}|{sd}"]]) for sd in (1, 2, 3)])
        gA = np.mean([np.mean([r["auc_K2ALL"] for r in res[f"{st}|{sd}"]]) for sd in (1, 2, 3)])
        P(f"\nReferensi AUROC: R1 (re-alignment closed-form per batch dari f_0) {gR:.2f} · K2(cabang ALL, 2× compute) {gA:.2f}\n")
        summ[(st, "R1")] = float(gR); summ[(st, "K2ALL")] = float(gA)
    tm = {a: float(np.mean([timing[k][a] for k in timing])) for a in S.ARMS}
    P("## Waktu (CPU, ms per batch, skor + update)\n\n" + " · ".join(f"{a} {v:.2f}" for a, v in tm.items()) +
      f"  · DOCO per batch (3060 GPU) {1000 * DOCO_BATCH_S:.0f} ms\n")
    # pre-registered verdict
    best = max(("B1", "B2", "B3"), key=lambda a: summ[("places365", a)]["dH"])
    def gates(a):
        g1 = summ[("places365", a)]["dH"] >= 1.0
        g2 = summ[("places365", a)]["acc"] - summ[("places365", "B0")]["acc"] >= -0.2
        g3 = summ[("ssb_hard", a)]["dH"] >= -0.2
        g4 = max(tm[a] - tm["B0"], 0) / (1000 * DOCO_BATCH_S) <= 0.10
        return {"G1": g1, "G2": g2, "G3": g3, "G4": g4}
    gb, g3 = gates(best), gates("B3")
    others = max(summ[("places365", a)]["H"] for a in ("B1", "B2", "B3P"))
    others_s = max(summ[("ssb_hard", a)]["H"] for a in ("B1", "B2", "B3P"))
    g5 = summ[("places365", "B3")]["H"] - others >= 0.2 and summ[("ssb_hard", "B3")]["H"] - others_s >= 0
    seeds_g1 = sum(x >= 0 for x in summ[("places365", best)]["dH_seeds"])
    if not (gb["G1"] and gb["G3"]):
        v = "NO-GO"
    elif seeds_g1 < 3:
        v = "INCONCLUSIVE"
    elif all(g3.values()) and g5:
        v = "GO"
    elif all(gb.values()):
        v = "GO-without-mechanism"
    else:
        v = "NO-GO"
    P(f"## Keputusan pra-registrasi\n\nArm terbaik B1–B3 di Places: {best} {json.dumps(gb)} · B3: {json.dumps(g3)} · G5 (mekanisme B3): {g5}\n\n**{v}**")
    json.dump({"summary": {f"{k[0]}|{k[1]}": v_ for k, v_ in summ.items()}, "timing": tm, "verdict": v, "best": best,
               "gates_best": gb, "gates_B3": g3, "G5": g5}, open(REPO / "research_integration/sprda/PILOT_VERDICT.json", "w"), indent=1)


if __name__ == "__main__":
    main()
