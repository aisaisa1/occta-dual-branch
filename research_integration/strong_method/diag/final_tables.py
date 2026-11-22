"""Final paper tables (CPU, read-only): VRDD vs DOCO+P1 on ImageNet-C (Table 1 setting) and LAION-C (Table 2 setting), 3060 only.
Per stream: mean +- std over seeds 1-3 of the per-seed means over domains (ACC, energy AUROC, H = per-domain harmonic mean).
Paired statistics over (stream, domain) units, seed-averaged first: mean difference, wins, Wilcoxon signed-rank p, sign test p.
Compute: runtime_s from metrics.json (DOCO A0 seeds 2-3 = harness; VRDD = PO_LR (+ PO_LR_ALL for the 2x detector path)).
Arms: DOCO+P1 (seed 1 = P1 cache, seeds 2-3 = harness A0, as in vrdd1x_table.py); VRDD-1x = PO_LR pred + PO_LR energy;
VRDD-2x = PO_LR pred + PO_LR_ALL energy.
  python -B research_integration/strong_method/diag/final_tables.py > research_integration/FINAL_TABLES_VRDD.md
"""
import glob
import json
import numpy as np
from scipy.stats import wilcoxon, binomtest
from sklearn.metrics import roc_auc_score

R = "E:/DOCO_SM/runs"
ST = ["places365", "textures", "inaturalist", "sun", "ssb_hard", "ninco"]
SETS = {"ImageNet-C (sev 5, 15 domains)": ("E:/DOCO_PREPROCESSING/FULL_TABLE1_CLEAN/P1", ["main", "seed2", "seed3"], 15),
        "LAION-C (sev 3, 6 domains)": ("E:/DOCO_PREPROCESSING/LAION_P1/P1", ["L_main", "seed2_laion", "seed3_laion"], 6)}


def lse(l):
    l = l.astype(np.float64); m = l.max(1); return m + np.log(np.exp(l - m[:, None]).sum(1))


H = lambda a, u: 2 * a * u / (a + u)  # noqa: E731


def doms(p):
    return [d.replace("\\", "/").split("/")[-1] for d in sorted(glob.glob(p + "/*")) if not d.endswith(".json")]


def rt(path):
    try:
        return json.load(open(path))["runtime_s"]
    except Exception:
        return np.nan


def collect(p1, tags, nd):
    # arr[stream][seed] = rows per domain: [aD, uD, hD, a1, u1, h1, u2, h2]; time[arm] list
    arr, tm = {}, {"DOCO": [], "PO_LR": [], "PO_LR_ALL": []}
    for st in ST:
        arr[st] = []
        for si, tag in enumerate(tags):
            rows = []
            for k in doms(f"{p1}/{st}/domains")[:nd]:
                if si == 0:
                    z = np.load(f"{p1}/{st}/domains/{k}/samples.npz")
                else:
                    z = np.load(f"{R}/{tag}/{st}/A0/{k}/outputs.npz"); tm["DOCO"].append(rt(f"{R}/{tag}/{st}/A0/{k}/metrics.json"))
                L0, y = z["logits"], z["labels"]
                o1 = np.load(f"{R}/{tag}/{st}/PO_LR/{k}/outputs.npz"); assert (o1["labels"] == y).all()
                L2 = np.load(f"{R}/{tag}/{st}/PO_LR_ALL/{k}/outputs.npz")["logits"]
                tm["PO_LR"].append(rt(f"{R}/{tag}/{st}/PO_LR/{k}/metrics.json"))
                tm["PO_LR_ALL"].append(rt(f"{R}/{tag}/{st}/PO_LR_ALL/{k}/metrics.json"))
                kn = y >= 0
                L1 = o1["logits"]
                a0 = (L0.argmax(1)[kn] == y[kn]).mean(); a1 = (L1.argmax(1)[kn] == y[kn]).mean()
                u0 = roc_auc_score(kn, lse(L0)); u1 = roc_auc_score(kn, lse(L1)); u2 = roc_auc_score(kn, lse(L2))
                rows.append([a0, u0, H(a0, u0), a1, u1, H(a1, u1), u2, H(a1, u2)])
            arr[st].append(100 * np.array(rows))
    return arr, tm


def fmt(v):
    return f"{np.mean(v):.2f} ± {np.std(v, ddof=1):.2f}"


def report(name, arr, tm):
    print(f"\n## {name}\n")
    print("| Stream | DOCO+P1 ACC | AUROC | H | VRDD-1x ACC | AUROC | H | VRDD-2x AUROC | H | dACC | dH (1x) | dH (2x) |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    seedmeans = []
    for st in ST:
        sm = np.array([s.mean(0) for s in arr[st]])  # seeds x 8
        seedmeans.append(sm)
        c = [fmt(sm[:, j]) for j in range(8)]
        d = sm[:, 3] - sm[:, 0]; d1 = sm[:, 5] - sm[:, 2]; d2 = sm[:, 7] - sm[:, 2]
        print(f"| {st} | {c[0]} | {c[1]} | {c[2]} | {c[3]} | {c[4]} | {c[5]} | {c[6]} | {c[7]} | {np.mean(d):+.2f} | {np.mean(d1):+.2f} | {np.mean(d2):+.2f} |")
    allm = np.mean(seedmeans, 0)  # seeds x 8 (mean over streams per seed)
    c = [fmt(allm[:, j]) for j in range(8)]
    print(f"| **Mean** | {c[0]} | {c[1]} | {c[2]} | {c[3]} | {c[4]} | {c[5]} | {c[6]} | {c[7]} | "
          f"{np.mean(allm[:, 3] - allm[:, 0]):+.2f} | {np.mean(allm[:, 5] - allm[:, 2]):+.2f} | {np.mean(allm[:, 7] - allm[:, 2]):+.2f} |")
    # paired over (stream, domain), seed-averaged
    U = np.concatenate([np.mean(arr[st], 0) for st in ST])
    print("\nPaired over (stream, domain) units, seed-averaged (n = %d):\n" % len(U))
    print("| Comparison | mean diff | wins | Wilcoxon p | sign-test p | streams with positive mean |")
    print("|---|---|---|---|---|---|")
    for lab, i, j in [("ACC VRDD - DOCO", 3, 0), ("H VRDD-1x - DOCO", 5, 2), ("H VRDD-2x - DOCO", 7, 2), ("AUROC VRDD-2x - DOCO", 6, 1)]:
        dd = U[:, i] - U[:, j]; w = int((dd > 0).sum()); nz = int((dd != 0).sum())
        ps = sum(np.mean(np.mean(arr[st], 0)[:, i] - np.mean(arr[st], 0)[:, j]) > 0 for st in ST)
        print(f"| {lab} | {dd.mean():+.2f} | {w}/{len(dd)} | {wilcoxon(dd).pvalue:.1e} | {binomtest(w, nz).pvalue:.1e} | {ps}/6 |")
    t = {k: np.nanmean(v) for k, v in tm.items()}
    print(f"\nCompute (mean runtime per domain, seeds 2-3 harness, RTX 3060): DOCO {t['DOCO']:.0f} s; VRDD-1x {t['PO_LR']:.0f} s "
          f"({t['PO_LR'] / t['DOCO']:.2f}x); VRDD-2x {t['PO_LR'] + t['PO_LR_ALL']:.0f} s ({(t['PO_LR'] + t['PO_LR_ALL']) / t['DOCO']:.2f}x).")


print("# Final VRDD tables (3060, seeds 1-3, energy AUROC, H = per-domain harmonic mean of ACC and AUROC)")
print("Generated by research_integration/strong_method/diag/final_tables.py. Std over seeds (ddof 1). No 5080 numbers.")
for name, (p1, tags, nd) in SETS.items():
    a, tm = collect(p1, tags, nd)
    report(name, a, tm)
