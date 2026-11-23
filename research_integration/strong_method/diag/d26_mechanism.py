"""d26b: mechanism of the FILTERED-vs-ALL detection effect (CPU, existing 3060 outputs, Places365 IN-C, seed 1). Descriptive
diagnostic; hypotheses and read-outs fixed here BEFORE looking at any d26 number.

Pairs (same images, same order, same seed): A0 (native DOCO, FILTERED) vs A0_ALL; PO_LR (VRDD cls path) vs PO_LR_ALL.
Score = energy LSE(z) (higher = known). Features f = (z - b) pinv(W)^T (exact final CLS, as D2/D10).
Hypotheses:
  M1 unknown pull-in   : the ALL - FILTERED AUROC gain comes from UNKNOWN scores (FILTERED makes unknowns look more known).
                         Read-out: score-swap decomposition. AUROC(known_F, unknown_A) - AUROC_F  vs  AUROC(known_A, unknown_F) - AUROC_F.
  M2 known lift        : the gain comes from KNOWN scores (ALL separates knowns upward). Same read-out, other term.
  M3 confirmation loop : FILTERED deficit grows along the stream and FILTERED leakage (unknowns admitted in batch t) is followed
                         by a shrinking known-unknown energy gap at t+1 more than at t-1 (direction control). Correlational only.
  M4 attractor         : FILTERED unknowns concentrate on fewer predicted classes than ALL unknowns (top-10 class share).
  M5 global rescale    : both groups move together (dE_k ~ dE_u); AUROC change then comes from dispersion, not location.
Source reference (d26a subset, batches 0,10,..,150): the same swap decomposition of each arm against the unadapted model.
Output logs/d26_mechanism.json.
"""
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

R = Path(__file__).resolve().parents[3]
P1 = Path("E:/DOCO_PREPROCESSING/FULL_TABLE1_CLEAN/P1/places365/domains")
RUNS = Path("E:/DOCO_SM/runs/main/places365")
D = sorted(p.name for p in P1.iterdir())
g = np.load(R / "research_integration/cgdc_mob/results/G1_SOURCE_FROZEN.npz")
W = g["W"].astype(np.float64); B = g["b"].astype(np.float64); PINV = np.linalg.pinv(W)
WN = W / np.linalg.norm(W, axis=1, keepdims=True)
ARMS = ["A0", "A0_ALL", "PO_LR", "PO_LR_ALL"]
PAIRS = [("A0", "A0_ALL"), ("PO_LR", "PO_LR_ALL")]


def lse(z):
    m = z.max(1, keepdims=True); return (np.log(np.exp(z - m).sum(1, keepdims=True)) + m)[:, 0]


def load(arm, d):
    if arm == "A0":
        z = np.load(P1 / d / "samples.npz"); return z["logits"].astype(np.float64), z["native_routing_mask"].astype(bool)
    z = np.load(RUNS / arm / d / "outputs.npz"); return z["logits"].astype(np.float64), z["used"].astype(bool)


def auc(sk, su):
    return 100 * roc_auc_score(np.r_[np.ones(len(sk)), np.zeros(len(su))], np.r_[sk, su])


def dprime(sk, su):
    return (sk.mean() - su.mean()) / np.sqrt(0.5 * (sk.var() + su.var()))


def top10_share(pred):
    c = np.bincount(pred, minlength=1000); return float(np.sort(c)[::-1][:10].sum() / max(1, c.sum()))


def per_domain(z, used, y):
    kn = y >= 0; E = lse(z)
    f = (z - B) @ PINV.T; fn = f / np.linalg.norm(f, axis=1, keepdims=True); mc = (fn @ WN.T).max(1)
    pred = z.argmax(1)
    bi = np.arange(len(y)) // 64
    chunks = [auc(E[kn & (bi // 26 == c)], E[~kn & (bi // 26 == c)]) for c in range(6)]
    return {"acc": 100 * float((pred[kn] == y[kn]).mean()), "auroc": auc(E[kn], E[~kn]),
            "E_k": float(E[kn].mean()), "E_u": float(E[~kn].mean()), "sd_k": float(E[kn].std()), "sd_u": float(E[~kn].std()),
            "dprime": float(dprime(E[kn], E[~kn])), "auroc_maxcos": auc(mc[kn], mc[~kn]),
            "maxcos_k": float(mc[kn].mean()), "maxcos_u": float(mc[~kn].mean()),
            "fnorm_k": float(np.linalg.norm(f[kn], axis=1).mean()), "fnorm_u": float(np.linalg.norm(f[~kn], axis=1).mean()),
            "top10_u": top10_share(pred[~kn]), "top10_k": top10_share(pred[kn]),
            "fa_u": float(used[~kn].mean()), "fr_k": float(1 - used[kn].mean()), "auroc_chunks": chunks}, E


def main():
    res = {a: [] for a in ARMS}; pair = {f"{f}|{a}": [] for f, a in PAIRS}; loop = {a: {"lead": [], "lag": []} for a in ("A0", "PO_LR")}
    src = np.load(R / "research_integration/strong_method/logs/d26_source_logits.npz") if (R / "research_integration/strong_method/logs/d26_source_logits.npz").is_file() else None
    srcdec = {a: [] for a in ARMS}
    for d in D:
        y = np.load(P1 / d / "samples.npz")["labels"]; kn = y >= 0
        Es, Us = {}, {}
        for a in ARMS:
            z, used = load(a, d); m, E = per_domain(z, used, y); res[a].append(m); Es[a] = E; Us[a] = used
        for f, a in PAIRS:
            Ef, Ea = Es[f], Es[a]
            base_f, base_a = auc(Ef[kn], Ef[~kn]), auc(Ea[kn], Ea[~kn])
            pair[f"{f}|{a}"].append({
                "dAUROC": base_a - base_f,
                "swap_unknown_from_ALL": auc(Ef[kn], Ea[~kn]) - base_f,   # M1 term
                "swap_known_from_ALL": auc(Ea[kn], Ef[~kn]) - base_f,     # M2 term
                "dE_k": float((Ea[kn] - Ef[kn]).mean()), "dE_u": float((Ea[~kn] - Ef[~kn]).mean()),
                "dsd_k": float(Ea[kn].std() - Ef[kn].std()), "dsd_u": float(Ea[~kn].std() - Ef[~kn].std())})
        for f in ("A0", "PO_LR"):  # M3: leakage at t vs gap change t->t+1 (lead) and t-1->t (lag, direction control)
            E = Es[f]; u = Us[f]; nb = len(y) // 64
            leak = np.array([(u[b * 64:(b + 1) * 64] & ~kn[b * 64:(b + 1) * 64]).sum() for b in range(nb)], float)
            gap = np.array([E[b * 64:(b + 1) * 64][kn[b * 64:(b + 1) * 64]].mean() - E[b * 64:(b + 1) * 64][~kn[b * 64:(b + 1) * 64]].mean() for b in range(nb)])
            dg = np.diff(gap)
            loop[f]["lead"] += list(zip(leak[:-1], dg)); loop[f]["lag"] += list(zip(leak[1:], dg))
        if src is not None:
            idx = src["idx"]; zs = src[d].astype(np.float64); Es0 = lse(zs); k2 = kn[idx]
            b0 = auc(Es0[k2], Es0[~k2])
            for a in ARMS:
                Ea = Es[a][idx]
                srcdec[a].append({"auroc_src": b0, "auroc_arm": auc(Ea[k2], Ea[~k2]),
                                  "swap_unknown_from_arm": auc(Es0[k2], Ea[~k2]) - b0, "swap_known_from_arm": auc(Ea[k2], Es0[~k2]) - b0,
                                  "acc_src": 100 * float((zs[k2].argmax(1) == y[idx][k2]).mean())})
    mean = lambda rows, k: float(np.mean([r[k] for r in rows]))
    out = {"arms": {a: {k: (mean(v, k) if k != "auroc_chunks" else list(np.mean([r[k] for r in v], 0))) for k in v[0]} for a, v in res.items()},
           "pairs": {p: {k: mean(v, k) for k in v[0]} | {"per_domain_dAUROC": [r["dAUROC"] for r in v],
                                                         "per_domain_swap_u": [r["swap_unknown_from_ALL"] for r in v]} for p, v in pair.items()},
           "loop": {f: {"corr_lead": float(np.corrcoef(*zip(*v["lead"]))[0, 1]), "corr_lag": float(np.corrcoef(*zip(*v["lag"]))[0, 1]),
                        "n": len(v["lead"])} for f, v in loop.items()},
           "arms_per_domain_auroc": {a: [r["auroc"] for r in v] for a, v in res.items()}}
    if src is not None:
        out["vs_source_subset"] = {a: {k: mean(v, k) for k in v[0]} for a, v in srcdec.items()}
    (R / "research_integration/strong_method/logs/d26_mechanism.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in out if k != "arms_per_domain_auroc"}, indent=1))


if __name__ == "__main__":
    main()
