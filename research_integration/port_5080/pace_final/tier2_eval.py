"""PACE final tier 2 evaluation (exploratory, seed 1, IN-C; frozen_config.yaml budget) from stored logits.

E5A unknown ratio r in {0, 0.10, 0.25, 0.50}:
  r 0.10 / 0.25 = tier-2 runs (05_unknown_ratio/P1_r0xx = DOCO+P1 cache, work_r0xx = PO_LR), r 0.50 = main runs (seed 1),
  r 0 = closed-set IN-C Part 1 (one 'closed' stream, AUROC / H undefined -> N/A, never synthesised).
  Systems: DOCO (A0), F (PO_LR), F+K2 all-target (K2 moments over every sample, default), F+K2 routed-known (moments over the
  PO_LR routed-known mask; < 2 routed -> EMA not updated, as E4 P2). No DINO logits exist for the new lists, so no fusion rows.
  Diagnostics: routing rate / precision (known among routed) / known recall, K2 effective N, known / unknown mean energy (lse).
E10 S1 (reversed order) vs S0 (official = main runs): each domain keeps its official sample list and loader order, so the
  frozen DINO logits of the official domain apply unchanged (labels checked). Systems: DOCO, F, F+K2, PACE (F+K2+DINO, z-sum),
  K2 / RunningZ state continual over the order actually run. Per-domain rows carry the position; S1 - S0 by domain identity.
Writes EXP/05_unknown_ratio/e5a_{per_domain,summary}.csv, EXP/10_continual/e10_{per_domain,summary,by_position}.csv (+ mirror).
  python -B -m research_integration.port_5080.pace_final.tier2_eval
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np

from research_integration.port_5080 import tables_part2 as T2
from research_integration.dual_backbone.final_system import RunningZ, logsm, lse
from research_integration.port_5080.pace_final.posthoc import K2G, feat, metr, to_logit
from research_integration.port_5080.pace_final.analysis import boot, wcsv, wjson, EXP, REPO, CORR_C

ST = ["places365", "textures", "inaturalist", "sun", "ssb_hard", "ninco"]
MIR = REPO / "research_integration/port_5080/PACE_FINAL"
S1 = list(reversed(CORR_C))
# PART 7 (amendment A7): r 0.75 / 0.90, non-native (E5.rule_gt_0_5); included once all 6 streams are COMPLETE (pace_e5_high.sh)
NOTE_HIGH = "exploratory, seed 1, non-native (known reduced), cluster = stream (6)"
HIGH = tuple((rk, r) for rk, r in (("r075", 0.75), ("r090", 0.90))
             if all(len(list((EXP / f"05_unknown_ratio/work_{rk}/DOCO_SM/runs/main" / st / "PO_LR").glob("*/COMPLETE.json"))) == 15
                    for st in ST))


def bench(p1, runs, corr):
    return {"p1": Path(p1), "runs": Path(runs), "tags": {1: "main"}, "corr": corr, "dino": T2.BENCH["imagenet_c"]["dino"]}


def routing(used, kn):
    return {"route_rate": 100 * float(used.mean()), "route_precision": 100 * float(kn[used].mean()) if used.any() else float("nan"),
            "known_recall": 100 * float(used[kn].mean()) if kn.any() else float("nan")}


def safe_metr(c, s, y, kn):
    if kn.all():
        return {"acc": 100 * float((c.argmax(1)[kn] == y[kn]).mean()), "auroc": float("nan"), "h": float("nan")}
    return metr(c, s, y, kn)


def e5_stream(b, st, r, sst=None):
    sst = sst or st
    keys = [f"{i:02d}_{c}" for i, c in enumerate(b["corr"])]
    ka, kr = K2G(), K2G()
    rows = []
    for i, k in enumerate(keys):
        za, zf = T2.load_a0(b, sst, 1, k), T2.load_run(b, sst, 1, "PO_LR", k)
        if za is None or zf is None:
            raise FileNotFoundError(f"E5A r{r} {st} {k}")
        y = zf["labels"]; assert np.array_equal(za["labels"], y), (r, st, k)
        kn, nb = y >= 0, len(y) // 64
        L0, L1 = za["logits"].astype(np.float32), zf["logits"].astype(np.float32)
        u0, u1 = za["native_routing_mask"].astype(bool), zf["used"].astype(bool)
        f1 = feat(L1)
        Ka = to_logit(ka(f1))
        n0 = len(kr.n_used); fb0 = kr.fallback
        Kr = to_logit(kr(f1, list(u1.reshape(nb, 64))))
        neff = float(np.mean(kr.n_used[n0:])) if len(kr.n_used) > n0 else float("nan")
        base = {"ratio": r, "stream": st, "domain_index": i, "domain": k, "seed": 1, "n": int(len(y)), "n_known": int(kn.sum()),
                "n_unknown": int((~kn).sum())}
        for name, L, u, extra in (("DOCO", L0, u0, {}), ("F", L1, u1, {}),
                                  ("F+K2 all-target", Ka, u1, {"k2_n_eff": 64.0, "k2_fallback_batches": 0}),
                                  ("F+K2 routed-known", Kr, u1, {"k2_n_eff": neff, "k2_fallback_batches": kr.fallback - fb0})):
            s = lse(L)
            rows.append({**base, "system": name, **safe_metr(logsm(L), s, y, kn), **routing(u, kn),
                         "energy_known": float(s[kn].mean()), "energy_unknown": float(s[~kn].mean()) if (~kn).any() else float("nan"),
                         **extra})
    return rows


def e5a():
    rows = []
    rows += e5_stream(T2.BENCH["closed"], "closed", 0.0, sst="places365")
    for rk, r in (("r010", 0.10), ("r025", 0.25)) + HIGH:
        b = bench(EXP / f"05_unknown_ratio/P1_{rk}/P1", EXP / f"05_unknown_ratio/work_{rk}/DOCO_SM/runs", CORR_C)
        for st in ST:
            rows += e5_stream(b, st, r)
    for st in ST:
        rows += e5_stream(T2.BENCH["imagenet_c"], st, 0.5)
    wcsv(EXP / "05_unknown_ratio/e5a_per_domain.csv", rows)
    systems = list(dict.fromkeys(x["system"] for x in rows))
    summ = []
    for r in (0.0, 0.10, 0.25, 0.5) + tuple(r for _, r in HIGH):
        R = [x for x in rows if x["ratio"] == r]
        sts = list(dict.fromkeys(x["stream"] for x in R))
        for n in systems:
            Q = [x for x in R if x["system"] == n]
            rec = {"ratio": r, "system": n, "streams": len(sts), "domains": len(Q), "n_per_domain": Q[0]["n"],
                   "known_per_domain": Q[0]["n_known"], "unknown_per_domain": Q[0]["n_unknown"]}
            for m in ("acc", "auroc", "h", "route_rate", "route_precision", "known_recall", "energy_known", "energy_unknown", "k2_n_eff"):
                v = [x.get(m, float("nan")) for x in Q]
                rec[m.upper() if m in ("acc", "auroc", "h") else m] = float(np.mean(v)) if not np.all(np.isnan(np.asarray(v, float))) else float("nan")
            for m in ("acc", "h"):  # CI of the system mean over streams (cluster bootstrap)
                if len(sts) > 1 and not np.isnan(rec[m.upper()]):
                    bt = boot({st: [float(np.mean([x[m] for x in Q if x["stream"] == st]))] for st in sts})
                    rec[f"{m.upper()}_ci_lo"], rec[f"{m.upper()}_ci_hi"] = bt["ci_lo"], bt["ci_hi"]
            if r > 0.5:
                rec["note"] = NOTE_HIGH
            summ.append(rec)
        if len(sts) > 1:
            for a, c in (("F+K2 all-target", "F+K2 routed-known"), ("F+K2 all-target", "F"), ("F", "DOCO"), ("F+K2 all-target", "DOCO")):
                for m in ("acc", "auroc", "h"):
                    units = {st: [float(np.mean([x[m] for x in R if x["system"] == a and x["stream"] == st]))
                                  - float(np.mean([x[m] for x in R if x["system"] == c and x["stream"] == st]))] for st in sts}
                    summ.append({"ratio": r, "system": f"{a} - {c}", "metric": m.upper(), **boot(units),
                                 "note": NOTE_HIGH if r > 0.5 else "exploratory, seed 1, cluster = stream (6)"})
        else:
            for a, c in (("F+K2 all-target", "F+K2 routed-known"), ("F+K2 all-target", "F"), ("F", "DOCO"), ("F+K2 all-target", "DOCO")):
                d = [x["acc"] for x in R if x["system"] == a]; e = [x["acc"] for x in R if x["system"] == c]
                summ.append({"ratio": r, "system": f"{a} - {c}", "metric": "ACC", "mean": float(np.mean(d) - np.mean(e)),
                             "note": "closed set, one stream (15 domains): no CI; AUROC / H N/A"})
    wcsv(EXP / "05_unknown_ratio/e5a_summary.csv", summ)
    if HIGH:  # descriptive, r > 0.5 only: routed-known K2 effective N and fallback batches (< 2 routed -> EMA not updated)
        fb = []
        for _, r in HIGH:
            for st in ST:
                Q = [x for x in rows if x["ratio"] == r and x["stream"] == st and x["system"] == "F+K2 routed-known"]
                fb.append({"ratio": r, "stream": st, "domains": len(Q), "batches_per_domain": Q[0]["n"] // 64,
                           "k2_n_eff_mean": float(np.nanmean([x["k2_n_eff"] for x in Q])),
                           "k2_fallback_batches_total": int(sum(x["k2_fallback_batches"] for x in Q)),
                           "k2_fallback_fraction": float(sum(x["k2_fallback_batches"] for x in Q)) / sum(x["n"] // 64 for x in Q),
                           "note": NOTE_HIGH})
        wcsv(EXP / "05_unknown_ratio/e5a_high_k2_fallback.csv", fb)
    return summ


def e10_stream(b, st, order):
    keys = [f"{i:02d}_{c}" for i, c in enumerate(order)]
    off = {c: f"{i:02d}_{c}" for i, c in enumerate(CORR_C)}
    k1 = K2G(); Z = {}

    def z(n, s):
        Z.setdefault(n, RunningZ())
        return Z[n](s)
    rows = []
    for pos, k in enumerate(keys):
        c = order[pos]
        za, zf = T2.load_a0(b, st, 1, k), T2.load_run(b, st, 1, "PO_LR", k)
        zd = np.load(b["dino"] / st / f"{off[c]}.npz")
        if za is None or zf is None:
            raise FileNotFoundError(f"E10 {st} {k}")
        y = zf["labels"]
        assert np.array_equal(za["labels"], y) and np.array_equal(zd["labels"], y), (st, k)
        kn = y >= 0
        L0, L1, Ld = za["logits"].astype(np.float32), zf["logits"].astype(np.float32), zd["logits"]
        K1 = to_logit(k1(feat(L1)))
        lpd, ed = logsm(Ld), lse(Ld)
        u0, u1 = za["native_routing_mask"].astype(bool), zf["used"].astype(bool)
        for name, (cl, s), u in (("DOCO", (logsm(L0), lse(L0)), u0), ("F", (logsm(L1), lse(L1)), u1), ("F+K2", (logsm(K1), lse(K1)), u1),
                                 ("PACE (F+K2+DINO)", ((logsm(K1) + lpd) / 2, z("v", lse(K1)) + z("d", ed)), u1)):
            rows.append({"stream": st, "position": pos, "corruption": c, "official_index": CORR_C.index(c), "system": name, "seed": 1,
                         **metr(cl, s, y, kn), **routing(u, kn)})
    return rows


def e10():
    b1 = bench(EXP / "10_continual/P1_S1/P1", EXP / "10_continual/work_S1/DOCO_SM/runs", S1)
    rows = []
    for st in ST:
        rows += [{"order": "S0", **x} for x in e10_stream(T2.BENCH["imagenet_c"], st, CORR_C)]
        rows += [{"order": "S1", **x} for x in e10_stream(b1, st, S1)]
    wcsv(EXP / "10_continual/e10_per_domain.csv", rows)
    systems = list(dict.fromkeys(x["system"] for x in rows))
    summ, bypos = [], []
    for n in systems:
        for o in ("S0", "S1"):
            Q = [x for x in rows if x["system"] == n and x["order"] == o]
            summ.append({"order": o, "system": n, **{m.upper(): float(np.mean([x[m] for x in Q])) for m in ("acc", "auroc", "h")},
                         **{m: float(np.mean([x[m] for x in Q])) for m in ("route_rate", "route_precision", "known_recall")}})
            for pos in range(15):
                P = [x for x in Q if x["position"] == pos]
                bypos.append({"order": o, "system": n, "position": pos, "corruption": P[0]["corruption"],
                              **{m.upper(): float(np.mean([x[m] for x in P])) for m in ("acc", "auroc", "h")}})
        for m in ("acc", "auroc", "h"):  # S1 - S0 by domain identity (same samples), cluster = stream
            units = {st: [float(np.mean([x[m] for x in rows if x["system"] == n and x["order"] == "S1" and x["stream"] == st]))
                          - float(np.mean([x[m] for x in rows if x["system"] == n and x["order"] == "S0" and x["stream"] == st]))] for st in ST}
            summ.append({"order": "S1 - S0", "system": n, "metric": m.upper(), **boot(units), "note": "exploratory, seed 1, cluster = stream (6)"})
    for o in ("S0", "S1"):  # PACE - DOCO and PACE - F under each order: is the ranking order-stable?
        for a, c in (("PACE (F+K2+DINO)", "DOCO"), ("PACE (F+K2+DINO)", "F+K2"), ("F+K2", "F"), ("F", "DOCO")):
            units = {st: [float(np.mean([x["h"] for x in rows if x["system"] == a and x["order"] == o and x["stream"] == st]))
                          - float(np.mean([x["h"] for x in rows if x["system"] == c and x["order"] == o and x["stream"] == st]))] for st in ST}
            summ.append({"order": o, "system": f"{a} - {c}", "metric": "H", **boot(units), "note": "exploratory, seed 1, cluster = stream (6)"})
    wcsv(EXP / "10_continual/e10_summary.csv", summ)
    wcsv(EXP / "10_continual/e10_by_position.csv", bypos)
    return summ


def main():
    s5, s10 = e5a(), e10()
    for d, fs in (("05_unknown_ratio", ("e5a_per_domain.csv", "e5a_summary.csv") + (("e5a_high_k2_fallback.csv",) if HIGH else ())),
                  ("10_continual", ("e10_per_domain.csv", "e10_summary.csv", "e10_by_position.csv"))):
        (MIR / d).mkdir(parents=True, exist_ok=True)
        for f in fs:
            shutil.copy(EXP / d / f, MIR / d / f)
    wjson(EXP / "05_unknown_ratio/tier2_eval_meta.json", {"label": "exploratory (tier 2, seed 1)", "E5A_ratios": [0, 0.10, 0.25, 0.50] + [r for _, r in HIGH],
          "E10_orders": ["S0 official (main)", "S1 reversed"], "no_dino_for_E5A": True})
    for r in s5 + s10:
        k = r.get("ratio", r.get("order"))
        if "metric" not in r:
            print("E5A" if "ratio" in r else "E10", k, r["system"], *(round(r[m], 2) for m in ("ACC", "AUROC", "H")),
                  *(f"{m}={r[m]:.1f}" for m in ("route_precision", "known_recall") if m in r))
        elif r["metric"] in ("H", "ACC") and ("p" in r or "ratio" in r):
            print("  ", k, r["system"], r["metric"], round(r["mean"], 2), [round(r.get("ci_lo", np.nan), 2), round(r.get("ci_hi", np.nan), 2)])


if __name__ == "__main__":
    main()
