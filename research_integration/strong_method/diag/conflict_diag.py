"""Diagnosis (CPU, read-only, descriptive; no config is selected from it): does OOD-filtered adaptation erode detection?
Factor = update set of the adapting ViT-B: FILTERED (DOCO routing admits predicted-ID samples: A0, PO_LR) vs ALL (every
sample enters the update: A0_ALL, PO_LR_ALL; run_sm8.py `_ALL`). Same images, order, seeds. 3060 runs only.
  D1  energy AUROC and ACC per arm; trade-off ALL - FILTERED (paired, per stream/domain, seed-averaged).
  D2  gap(t) = AUROC(PO_LR_ALL) - AUROC(PO_LR) along the stream (domain index): slope per seed-stream, early vs late.
  D3  admitted unknowns (FA_U) of the filtered arm along the stream (contamination of the update set).
  D4  energy separation: mean LSE of knowns / unknowns and d' per arm.
Caveat: domain index and corruption type are the same variable (fixed order), so D2/D3 trends mix time and corruption;
paired gaps cancel the shared difficulty of a domain but not an arm x corruption interaction. No non-adapted source run
on the OOD streams exists, so erosion is measured relative to the ALL arm, not to the source model.
  python -B research_integration/strong_method/diag/conflict_diag.py
"""
import glob
import json
import os

import numpy as np
from scipy.stats import ttest_1samp, wilcoxon
from sklearn.metrics import roc_auc_score

R = "E:/DOCO_SM/runs"
ST = ["places365", "textures", "inaturalist", "sun", "ssb_hard", "ninco"]
SETS = {"imagenet_c": ("E:/DOCO_PREPROCESSING/FULL_TABLE1_CLEAN/P1", ["main", "seed2", "seed3"], 15),
        "laion_c": ("E:/DOCO_PREPROCESSING/LAION_P1/P1", ["L_main", "seed2_laion", "seed3_laion"], 6)}
OUT = "research_integration/strong_method/diag/CONFLICT_DIAG"


def lse(l):
    l = l.astype(np.float64); m = l.max(1); return m + np.log(np.exp(l - m[:, None]).sum(1))


def doms(p):
    return [os.path.basename(d) for d in sorted(glob.glob(p + "/*")) if os.path.isdir(d)]


def stats(L, y, used):
    kn = y >= 0; e = lse(L)
    ek, eu = e[kn], e[~kn]
    dp = (ek.mean() - eu.mean()) / np.sqrt(0.5 * (ek.var() + eu.var()))
    r = {"acc": 100 * (L.argmax(1)[kn] == y[kn]).mean(), "auroc": 100 * roc_auc_score(kn, e),
         "e_known": ek.mean(), "e_unk": eu.mean(), "dprime": dp}
    if used is not None:
        u = np.asarray(used, bool); r["fa_u"] = 100 * u[~kn].mean(); r["fr_s"] = 100 * (~u[kn]).mean()
    return r


def load(p1, tag, si, st, arm, k):
    if arm == "A0" and si == 0:
        z = np.load(f"{p1}/{st}/domains/{k}/samples.npz", allow_pickle=True)
        return z["logits"], z["labels"], z["native_routing_mask"]
    d = f"{R}/{tag}/{st}/{arm}/{k}"
    if not os.path.isfile(f"{d}/COMPLETE.json"):
        return None
    z = np.load(f"{d}/outputs.npz")
    return z["logits"], z["labels"], z["used"]


def main():
    os.makedirs(OUT, exist_ok=True)
    rows = []
    for sname, (p1, tags, nd) in SETS.items():
        for st in ST:
            ks = doms(f"{p1}/{st}/domains")[:nd]
            for si, tag in enumerate(tags):
                for arm in ("A0", "A0_ALL", "PO_LR", "PO_LR_ALL"):
                    for i, k in enumerate(ks):
                        o = load(p1, tag, si, st, arm, k)
                        if o is None:
                            continue
                        r = stats(*o); r.update(set=sname, stream=st, seed=si + 1, arm=arm, idx=i, domain=k)
                        rows.append(r)
    keys = ["set", "stream", "seed", "arm", "idx", "domain", "acc", "auroc", "e_known", "e_unk", "dprime", "fa_u", "fr_s"]
    with open(f"{OUT}/per_domain.csv", "w") as f:
        f.write(",".join(keys) + "\n")
        for r in rows:
            f.write(",".join(str(r.get(c, "")) if not isinstance(r.get(c), float) else f"{r[c]:.4f}" for c in keys) + "\n")

    def get(sname, arm, key, seeds=(1, 2, 3)):
        # dict (stream, idx) -> seed-mean, only units with every requested seed
        d = {}
        for r in rows:
            if r["set"] == sname and r["arm"] == arm and r["seed"] in seeds and key in r:
                d.setdefault((r["stream"], r["idx"]), {})[r["seed"]] = r[key]
        return {u: np.mean(list(v.values())) for u, v in d.items() if len(v) == len(seeds)}

    def paired(sname, a, b, key, seeds=(1, 2, 3)):
        A, B = get(sname, a, key, seeds), get(sname, b, key, seeds)
        u = sorted(set(A) & set(B))
        return np.array([A[x] - B[x] for x in u]), u

    rep = {}
    L = ["# Diagnosis: does OOD-filtered adaptation erode detection? (3060, descriptive, no selection)", "",
         "FILTERED = update set chosen by DOCO routing (A0, PO_LR). ALL = every sample enters the update (A0_ALL, PO_LR_ALL).",
         "Paired over (stream, domain) units, seed-averaged. Caveats in conflict_diag.py docstring.", ""]
    for sname in SETS:
        L += [f"## {sname}", "", "### D1 trade-off: ALL - FILTERED", "",
              "| pair | seeds | n | dACC | dAUROC | dAUROC wins | Wilcoxon p (AUROC) | d dprime |", "|---|---|---|---|---|---|---|---|"]
        for a, b, sd in [("PO_LR_ALL", "PO_LR", (1, 2, 3)), ("A0_ALL", "A0", (1,)), ("A0_ALL", "A0", (2,))]:
            da, u = paired(sname, a, b, "acc", sd)
            if len(u) == 0:
                continue
            du, _ = paired(sname, a, b, "auroc", sd); dd, _ = paired(sname, a, b, "dprime", sd)
            p = wilcoxon(du).pvalue if len(du) > 5 else float("nan")
            L.append(f"| {a} - {b} | {','.join(map(str, sd))} | {len(u)} | {da.mean():+.2f} | {du.mean():+.2f} | "
                     f"{int((du > 0).sum())}/{len(du)} | {p:.1e} | {dd.mean():+.3f} |")
            rep[f"{sname}:{a}-{b}:s{sd}"] = {"n": len(u), "dacc": da.mean(), "dauroc": du.mean(), "wins": int((du > 0).sum()), "p": p}
        # D2 gap along the stream
        L += ["", "### D2 detection gap along the stream: AUROC(PO_LR_ALL) - AUROC(PO_LR) by domain index", ""]
        nd = SETS[sname][2]
        G = {}
        for r in rows:
            if r["set"] == sname and r["arm"] in ("PO_LR", "PO_LR_ALL"):
                G.setdefault((r["stream"], r["seed"], r["idx"]), {})[r["arm"]] = r["auroc"]
        curves = {}
        for (st, sd, i), v in G.items():
            if len(v) == 2:
                curves.setdefault((st, sd), np.full(nd, np.nan))[i] = v["PO_LR_ALL"] - v["PO_LR"]
        C = np.array([c for c in curves.values() if not np.isnan(c).any()])
        slopes = np.array([np.polyfit(np.arange(nd), c, 1)[0] for c in C])
        h = nd // 3
        early, late = C[:, :h].mean(1), C[:, -h:].mean(1)
        L.append("| idx | " + " | ".join(str(i) for i in range(nd)) + " |")
        L.append("|---|" + "---|" * nd)
        L.append("| mean gap | " + " | ".join(f"{x:+.2f}" for x in C.mean(0)) + " |")
        L += ["", f"Seed-streams: {len(C)}. Slope of gap per domain step: mean {slopes.mean():+.3f} pp "
                  f"(positive in {int((slopes > 0).sum())}/{len(slopes)}, t-test p {ttest_1samp(slopes, 0).pvalue:.1e}). "
                  f"First {h} domains mean gap {early.mean():+.2f}, last {h} {late.mean():+.2f} "
                  f"(late - early {np.mean(late - early):+.2f}, Wilcoxon p {wilcoxon(late - early).pvalue:.1e})."]
        rep[f"{sname}:gap_curve"] = [round(float(x), 3) for x in C.mean(0)]
        rep[f"{sname}:gap_slope"] = {"mean": float(slopes.mean()), "pos": int((slopes > 0).sum()), "n": len(slopes)}
        # D3 contamination of the filtered update set
        L += ["", "### D3 unknowns admitted to the filtered update (FA_U %) and knowns rejected (FR_S %) by domain index", "",
              "| arm | " + " | ".join(str(i) for i in range(nd)) + " | mean |", "|---|" + "---|" * (nd + 1)]
        for arm in ("A0", "PO_LR"):
            for key in ("fa_u", "fr_s"):
                M = get(sname, arm, key)
                if not M:
                    continue
                v = np.array([[M[(st, i)] for i in range(nd)] for st in ST if all((st, i) in M for i in range(nd))])
                L.append(f"| {arm} {key} | " + " | ".join(f"{x:.1f}" for x in v.mean(0)) + f" | {v.mean():.1f} |")
                rep[f"{sname}:{arm}:{key}"] = [round(float(x), 2) for x in v.mean(0)]
        # D4 energy levels
        L += ["", "### D4 energy (LSE) of knowns / unknowns and d' (seed-averaged mean over units)", "",
              "| arm | E known | E unknown | d' | AUROC | ACC |", "|---|---|---|---|---|---|"]
        for arm in ("A0", "PO_LR", "PO_LR_ALL"):
            vals = [get(sname, arm, k) for k in ("e_known", "e_unk", "dprime", "auroc", "acc")]
            if vals[0]:
                L.append(f"| {arm} | " + " | ".join(f"{np.mean(list(v.values())):.3f}" for v in vals) + " |")
        L.append("")
    open(f"{OUT}/REPORT.md", "w", encoding="utf-8").write("\n".join(L))
    json.dump(rep, open(f"{OUT}/summary.json", "w"), indent=1, default=float)
    print("\n".join(L))


if __name__ == "__main__":
    main()
