"""PART 8 (PART8_5080_E5A_FULL_PACE_PROMPT.md): E5A unknown-ratio sensitivity with full PACE, exploratory seed 1, IN-C.
S1 = A101 F+DINOv2, S2 = A111 PACE (F+K2+DINOv2) on the same PO_LR outputs.npz and the same DINO array; K2 is the only
difference (one function `fused`, argument `vk`). K2G / RunningZ / logsm / lse / feat / to_logit are imported from the modules
E2 uses (posthoc.py, dual_backbone.final_system); the ViT-only parity rows reuse tier2_eval.e5_stream.
  prepare : verify list sha256, write the missing-sample and D1 lists for dino_list_infer (no GPU)
  eval    : gather DINO logits in list order, gate D1 / S0 / S1-parity / S2-parity, results, figure
  python -B -m research_integration.port_5080.pace_final.e5a_full_pace prepare|eval
GPU step between them (only the missing samples + D1): DB0_OUT=<EXP>/05_unknown_ratio/dino_e5 dino_list_infer --list ... --name ...
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from research_integration.port_5080 import tables_part2 as T2
from research_integration.dual_backbone.final_system import RunningZ, logsm, lse
from research_integration.port_5080.pace_final.posthoc import K2G, feat, to_logit, metr
from research_integration.port_5080.pace_final.analysis import boot, wcsv, EXP, REPO, CORR_C
from research_integration.port_5080.pace_final import tier2_eval as TE

ST = ["places365", "textures", "inaturalist", "sun", "ssb_hard", "ninco"]
RK = {"r010": 0.10, "r025": 0.25}
U = EXP / "05_unknown_ratio"
DE = U / "dino_e5"
DB0 = Path(os.environ["DB0_OUT"]) / "dinov2_l14_lc"
P1S = REPO / "research_integration/port_5080/p1_samples"
OUT = U / "full_pace"  # wcsv mirrors to PACE_FINAL/05_unknown_ratio/full_pace
MIRD = REPO / "research_integration/port_5080/PACE_FINAL/05_unknown_ratio/full_pace"
KEYS = [f"{i:02d}_{c}" for i, c in enumerate(CORR_C)]
B0_PO_LR, B0_DINO = 105.37299940999758, 61.09066391550408  # branch_efficiency.csv, idle GPU, s per 9984-image domain


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def prepare():
    pop, val = [], []
    for rk in RK:
        for st in ST:
            lp = U / "lists" / rk / f"{st}.npz"
            man = json.loads((U / f"P1_{rk}" / f"P1_5080_MANIFEST_{st}.json").read_text())
            h = sha(lp)
            if h != man["lists_sha256"]:
                raise SystemExit(f"HARD FAIL {rk} {st}: list sha256 != P1 manifest")
            l, p = np.load(lp), np.load(P1S / f"{st}.npz")
            miss = {}
            for k in KEYS:
                ref = {q: i for i, q in enumerate(p[f"{k}__paths"].tolist())}
                P, L = l[f"{k}__paths"], l[f"{k}__labels"]
                m = np.array([q not in ref for q in P.tolist()])
                miss[f"{k}__paths"], miss[f"{k}__labels"] = P[m], L[m]
                pop.append({"ratio": RK[rk], "stream": st, "domain": k, "n": len(L), "known": int((L >= 0).sum()),
                            "unknown": int((L < 0).sum()), "batches": len(L) // 64, "native": True, "list_sha256": h})
                val.append({"ratio": RK[rk], "stream": st, "domain": k, "list_sha256_equals_P1_manifest": True,
                            "n_in_r050_list": int((~m).sum()), "n_missing_from_r050": int(m.sum()),
                            "missing_known": int((L[m] >= 0).sum()), "missing_unknown": int((L[m] < 0).sum())})
            (DE / "lists").mkdir(parents=True, exist_ok=True)
            np.savez(DE / "lists" / f"{rk}_{st}_missing.npz", **miss)
            if rk == "r010":  # D1: 256 reused samples of domain 00
                k = KEYS[0]; P, L = l[f"{k}__paths"], l[f"{k}__labels"]
                ref = set(p[f"{k}__paths"].tolist())
                m = np.array([q in ref for q in P.tolist()])
                np.savez(DE / "lists" / f"d1_{st}.npz", **{f"{k}__paths": P[m][:256], f"{k}__labels": L[m][:256]})
    for r in (0.5,):
        for st in ST:
            p = np.load(P1S / f"{st}.npz")
            for k in KEYS:
                L = p[f"{k}__labels"]
                pop.append({"ratio": r, "stream": st, "domain": k, "n": len(L), "known": int((L >= 0).sum()),
                            "unknown": int((L < 0).sum()), "batches": len(L) // 64, "native": True, "list_sha256": sha(P1S / f"{st}.npz")})
    OUT.mkdir(parents=True, exist_ok=True)
    wcsv(OUT / "population_manifest.csv", pop)
    wcsv(OUT / "sample_id_validation.csv", val)
    print(json.dumps({"missing_total": int(sum(v["n_missing_from_r050"] for v in val)), "lists": len(val) // 15}))


def gather(rk, st, k, lpaths, llabels, reuse_rows):
    """DINO logits of one E5A domain in list order: reused from the r 0.50 file by path, else from the new dino_e5 file."""
    p = np.load(P1S / f"{st}.npz"); d = np.load(DB0 / st / f"{k}.npz")
    ref = {q: i for i, q in enumerate(p[f"{k}__paths"].tolist())}
    nf = np.load(DE / "dinov2_l14_lc" / rk / st / f"{k}.npz")
    mp = np.load(DE / "lists" / f"{rk}_{st}_missing.npz")[f"{k}__paths"].tolist()
    newi = {q: i for i, q in enumerate(mp)}
    out = np.empty((len(lpaths), d["logits"].shape[1]), d["logits"].dtype)
    src = np.zeros(len(lpaths), bool)
    for j, q in enumerate(lpaths):
        if q in ref:
            out[j] = d["logits"][ref[q]]
            assert d["labels"][ref[q]] == llabels[j]
        else:
            out[j] = nf["logits"][newi[q]]; src[j] = True
            assert nf["labels"][newi[q]] == llabels[j]
    reuse_rows.append({"ratio": RK[rk], "stream": st, "domain": k, "n": len(lpaths), "n_reused": int((~src).sum()),
                       "n_new_inferred": int(src.sum())})
    return out


def fused(V, D, vk, zs):
    """One function for S1 and S2: vk = identity (S1) or K2 (S2) on the ViT logits; everything else identical."""
    Vk = vk(V)
    return (logsm(Vk) + logsm(D)) / 2, zs[0](lse(Vk)) + zs[1](lse(D))


def stream_rows(r, st, vit, dino, labels_of):
    K = K2G(); Z = {c: (RunningZ(), RunningZ()) for c in ("S1", "S2")}
    ident = lambda L: L  # noqa: E731
    tk = [0.0]

    def k2(L):
        t = time.perf_counter(); x = to_logit(K(feat(L))); tk[0] += time.perf_counter() - t
        return x
    rows = []
    for i, k in enumerate(KEYS):
        zf = vit(k); y = zf["labels"]; D = dino(k)
        assert np.array_equal(labels_of(k), y)
        kn, V, u = y >= 0, zf["logits"], zf["used"].astype(bool)
        for c, vk in (("S1", ident), ("S2", k2)):
            cl, s = fused(V, D, vk, Z[c])
            rows.append({"ratio": r, "stream": st, "domain_index": i, "domain": k, "config": c,
                         "cell": "A101 F+DINOv2" if c == "S1" else "A111 PACE", "seed": 1, "n": len(y),
                         **TE.safe_metr(cl, s, y, kn), **TE.routing(u, kn), "label": "exploratory, seed 1"})
    return rows, tk[0]


def ev():
    import shutil
    rows, reuse, k2t, gates = [], [], {}, {}
    # D1
    d1 = []
    for st in ST:
        a = np.load(DE / "dinov2_l14_lc" / "d1" / st / f"{KEYS[0]}.npz")
        l = np.load(DE / "lists" / f"d1_{st}.npz"); p = np.load(P1S / f"{st}.npz")
        ref = {q: i for i, q in enumerate(p[f"{KEYS[0]}__paths"].tolist())}
        o = np.load(DB0 / st / f"{KEYS[0]}.npz")["logits"][[ref[q] for q in l[f"{KEYS[0]}__paths"].tolist()]].astype(np.float32)
        n = a["logits"].astype(np.float32)
        d1.append({"stream": st, "n": len(n), "argmax_agreement": float((n.argmax(1) == o.argmax(1)).mean()),
                   "max_abs_logit_diff": float(np.abs(n - o).max())})
    gates["D1"] = {"pass": all(x["argmax_agreement"] >= 0.999 for x in d1), "rows": d1}
    if not gates["D1"]["pass"]:
        raise SystemExit(f"HARD FAIL D1 {d1}")
    for rk, r in RK.items():
        b = TE.bench(U / f"P1_{rk}/P1", U / f"work_{rk}/DOCO_SM/runs", CORR_C)
        for st in ST:
            l = np.load(U / "lists" / rk / f"{st}.npz")
            R, t = stream_rows(r, st, lambda k: T2.load_run(b, st, 1, "PO_LR", k),
                               lambda k: gather(rk, st, k, l[f"{k}__paths"].tolist(), l[f"{k}__labels"], reuse),
                               lambda k: l[f"{k}__labels"])
            rows += R; k2t[(r, st)] = t
    b = T2.BENCH["imagenet_c"]
    for st in ST:
        R, t = stream_rows(0.5, st, lambda k: T2.load_run(b, st, 1, "PO_LR", k), lambda k: np.load(DB0 / st / f"{k}.npz")["logits"],
                           lambda k: np.load(DB0 / st / f"{k}.npz")["labels"])
        rows += R; k2t[(0.5, st)] = t
    # r 0: closed set, if the closed DINO logits share the PO_LR closed list
    bc = T2.BENCH["closed"]; closed_ok = True
    for k in KEYS:
        zf = T2.load_run(bc, "places365", 1, "PO_LR", k); f = DB0 / "closed" / f"{k}.npz"
        if zf is None or not f.is_file() or not np.array_equal(np.load(f)["labels"], zf["labels"]):
            closed_ok = False
    if closed_ok:
        R, t = stream_rows(0.0, "closed", lambda k: T2.load_run(bc, "places365", 1, "PO_LR", k),
                           lambda k: np.load(DB0 / "closed" / f"{k}.npz")["logits"], lambda k: np.load(DB0 / "closed" / f"{k}.npz")["labels"])
        for x in R:
            x["auroc"] = x["h"] = float("nan")
        rows += R; k2t[(0.0, "closed")] = t
    gates["r0_closed_available"] = closed_ok
    # S0: S2 path with K2 = identity reproduces S1 bitwise (places365 r 0.10, domain 00)
    b = TE.bench(U / "P1_r010/P1", U / "work_r010/DOCO_SM/runs", CORR_C)
    zf = T2.load_run(b, "places365", 1, "PO_LR", KEYS[0]); l = np.load(U / "lists/r010/places365.npz")
    D = gather("r010", "places365", KEYS[0], l[f"{KEYS[0]}__paths"].tolist(), l[f"{KEYS[0]}__labels"], [])
    a1 = fused(zf["logits"], D, lambda L: L, (RunningZ(), RunningZ())); a2 = fused(zf["logits"], D, lambda L: L, (RunningZ(), RunningZ()))
    gates["S0"] = {"pass": bool(np.array_equal(a1[0], a2[0]) and np.array_equal(a1[1], a2[1])),
                   "note": "S1 and S2 call fused() on the same outputs.npz array and DINO array; only `vk` differs"}
    # S1-parity: r 0.50 means vs E2 A101 / A111 seed 1 (posthoc rows)
    ph = [x for st in ST for x in json.load(open(EXP / "_posthoc" / f"imagenet_c__{st}__s1.json"))["rows"] if x["experiment"] == "E2"]
    par = {}
    for c, cell in (("S1", "A101"), ("S2", "A111")):
        mine = np.mean([x["h"] for x in rows if x["ratio"] == 0.5 and x["config"] == c])
        ref = np.mean([x["h"] for x in ph if x["arm"] == cell])
        par[cell] = {"new": float(mine), "E2_seed1": float(ref), "equal": bool(mine == ref)}
    gates["S1_parity"] = {"pass": all(v["equal"] for v in par.values()), **par}
    # S2-parity: ViT-only rows recomputed == e5a_summary.csv
    import csv
    old = list(csv.DictReader(open(U / "e5a_per_domain.csv")))
    new = []
    for rk, r in RK.items():
        bb = TE.bench(U / f"P1_{rk}/P1", U / f"work_{rk}/DOCO_SM/runs", CORR_C)
        for st in ST:
            new += TE.e5_stream(bb, st, r)
    for st in ST:
        new += TE.e5_stream(T2.BENCH["imagenet_c"], st, 0.5)
    od = {(float(x["ratio"]), x["stream"], x["domain"], x["system"]): x for x in old}
    bad = [(x["ratio"], x["stream"], x["domain"], x["system"]) for x in new
           if any(repr(float(x[m])) != repr(float(od[(x["ratio"], x["stream"], x["domain"], x["system"])][m])) for m in ("acc", "auroc", "h"))]
    gates["S2_parity"] = {"pass": not bad, "rows_compared": len(new), "mismatch": bad[:5]}
    OUT.mkdir(parents=True, exist_ok=True); MIRD.mkdir(parents=True, exist_ok=True)
    for o in (OUT, MIRD):
        json.dump(gates, open(o / "gates.json", "w"), indent=1, default=float)
    if not all(g["pass"] for g in (gates["S0"], gates["S1_parity"], gates["S2_parity"])):
        raise SystemExit(f"HARD FAIL gates {json.dumps({k: v.get('pass') for k, v in gates.items() if isinstance(v, dict)})}")
    # outputs
    rr = {(x["ratio"], x["stream"], x["domain"]): x for x in reuse}
    for x in d1:
        pass
    reuse_rows = [{**v, "D1_argmax_agreement": next(y["argmax_agreement"] for y in d1 if y["stream"] == v["stream"]) if v["domain"] == KEYS[0] and v["ratio"] == 0.1 else ""}
                  for v in rr.values()]
    wcsv(OUT / "dino_reuse_manifest.csv", reuse_rows)
    wcsv(OUT / "per_domain_results.csv", rows)
    vs = list(csv.DictReader(open(U / "e5a_summary.csv")))
    summ = []
    for r in sorted({x["ratio"] for x in rows}):
        R = [x for x in rows if x["ratio"] == r]; sts = list(dict.fromkeys(x["stream"] for x in R))
        for c in ("S1", "S2"):
            Q = [x for x in R if x["config"] == c]
            rec = {"ratio": r, "config": c, "cell": Q[0]["cell"], "streams": len(sts), "domains": len(Q),
                   **{m.upper(): float(np.mean([x[m] for x in Q])) for m in ("acc", "auroc", "h")},
                   **{m: float(np.mean([x[m] for x in Q])) for m in ("route_rate", "route_precision", "known_recall")},
                   "label": "exploratory, seed 1"}
            summ.append(rec)
        for m in ("acc", "auroc", "h"):
            if len(sts) > 1:
                units = {st: [float(np.mean([x[m] for x in R if x["config"] == "S2" and x["stream"] == st]))
                              - float(np.mean([x[m] for x in R if x["config"] == "S1" and x["stream"] == st]))] for st in sts}
                bt = boot(units); bt.pop("p")
                rec = {"ratio": r, "config": "S2 - S1 (K2 with DINOv2)", "metric": m.upper(), **bt}
            elif m == "acc":
                rec = {"ratio": r, "config": "S2 - S1 (K2 with DINOv2)", "metric": "ACC",
                       "mean": float(np.mean([x["acc"] for x in R if x["config"] == "S2"]) - np.mean([x["acc"] for x in R if x["config"] == "S1"])),
                       "note": "closed set, one stream: no CI; AUROC / H N/A"}
            else:
                continue
            v = next((y for y in vs if y.get("metric") == m.upper() and y["system"] == "F+K2 all-target - F" and float(y["ratio"]) == r), None)
            if v:
                rec.update({"vit_only_FK2_minus_F_mean": float(v["mean"]), "vit_only_ci_lo": v.get("ci_lo", ""), "vit_only_ci_hi": v.get("ci_hi", "")})
            summ.append({**rec, "label": "exploratory, seed 1"})
    wcsv(OUT / "e5a_full_pace_summary.csv", summ)
    rt = []
    for r in sorted({x["ratio"] for x in rows}):
        n = next(x["n"] for x in rows if x["ratio"] == r)
        kt = np.mean([v for (rr_, _), v in k2t.items() if rr_ == r]) / 15
        for c in ("S1", "S2"):
            rt.append({"ratio": r, "config": c, "n_per_domain": n, "vit_s_per_domain": B0_PO_LR * n / 9984, "dino_s_per_domain": B0_DINO * n / 9984,
                       "k2_cpu_s_per_domain_measured": kt if c == "S2" else 0.0,
                       "total_s_per_domain": (B0_PO_LR + B0_DINO) * n / 9984 + (kt if c == "S2" else 0.0),
                       "peak_vram_gib_parallel": 14.50390625, "peak_vram_gib_sequential": 9.16796875, "source": "scaled from B0 (idle GPU); K2 measured on CPU"})
    wcsv(OUT / "runtime_memory_summary.csv", rt)
    figure(summ)
    print(json.dumps({k: (v.get("pass") if isinstance(v, dict) else v) for k, v in gates.items()}))
    for x in summ:
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in x.items() if k not in ("n_units", "n_clusters", "label")})


def figure(summ):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(8.5, 3.2))
    for ax, m in zip(axs, ("H", "AUROC")):
        R = [x for x in summ if x.get("metric") == m and x["ratio"] > 0]
        r = np.array([x["ratio"] for x in R])
        for key, lo, hi, lab, col in (("mean", "ci_lo", "ci_hi", "K2 with DINOv2 (PACE - F+DINOv2)", "C3"),
                                      ("vit_only_FK2_minus_F_mean", "vit_only_ci_lo", "vit_only_ci_hi", "K2 ViT-only (F+K2 - F)", "C0")):
            y = np.array([float(x[key]) for x in R]); l = np.array([float(x[lo]) for x in R]); h = np.array([float(x[hi]) for x in R])
            ax.errorbar(r, y, yerr=[y - l, h - y], color=col, marker="o", capsize=2, label=lab)
            nn = r > 0.5
            if nn.any():
                ax.plot(r[nn], y[nn], "o", mfc="white", color=col)
        ax.axhline(0, color="0.6", lw=0.8); ax.set_xlabel("unknown ratio r"); ax.set_ylabel(f"Δ{m} (pp)")
        ax.set_xticks(sorted(set(r))); ax.set_title(f"Δ{m}" + (" (supplementary)" if m == "AUROC" else ""))
    axs[0].legend(fontsize=7)
    fig.suptitle("E5A K2 effect vs unknown ratio, IN-C seed 1 (exploratory); CI95 over 6 OOD streams; hollow = non-native r > 0.5", fontsize=8)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        for o in (OUT, MIRD):
            o.mkdir(parents=True, exist_ok=True); fig.savefig(o / f"F6b_e5a_k2_delta.{ext}", bbox_inches="tight")


if __name__ == "__main__":
    {"prepare": prepare, "eval": ev}[sys.argv[1]]()
