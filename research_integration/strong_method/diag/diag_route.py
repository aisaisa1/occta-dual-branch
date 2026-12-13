"""D-ROUTE (frozen with PILOT_TRIADE_FCLW.md): is frozen DINOv2 a purer routing signal than the adapting ViT?
  run:  python -B -m research_integration.strong_method.diag.diag_route > research_integration/strong_method/logs/diag_route.md
Descriptive; CPU; reads stored 3060 logits only.
"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from research_integration.dual_backbone.final_system import RunningZ, lse
from research_integration.strong_method.diag.pilot_triade_fc import DINO, LOG, RUNS, ST, TAG, boot_ci

SC = ["V", "D", "F"]


def purity(s, kn):
    vals = []
    for i in range(0, len(s), 64):
        x, k = s[i:i + 64], kn[i:i + 64]
        nk = int(k.sum())
        if 0 < nk < len(k):
            top = np.argsort(-x, kind="stable")[:nk]
            vals.append(k[top].mean())
    return 100 * float(np.mean(vals)) if vals else np.nan


def collect():
    rows = []
    for (bench, seed), tag in TAG.items():
        for st in ST:
            zv, zd = RunningZ(), RunningZ()
            keys = sorted(Path(p).name for p in glob.glob(str(RUNS / tag / st / "PO_LR" / "*")) if Path(p).is_dir())
            assert len(keys) == (15 if bench == "imagenet_c" else 6), (tag, st, keys)
            for j, k in enumerate(keys):
                zV = np.load(RUNS / tag / st / "PO_LR" / k / "outputs.npz")
                y = zV["labels"]; kn = y >= 0
                dz = np.load(DINO / bench / st / f"{k}.npz"); Ld = dz["logits"]; assert len(Ld) == len(y)
                if "labels" in dz.files:
                    assert np.array_equal(dz["labels"], y)
                sV, sD = lse(zV["logits"]), lse(Ld)
                s = {"V": sV, "D": sD, "F": zv(sV) + zd(sD)}
                for a in SC:
                    rows.append(dict(bench=bench, seed=seed, stream=st, domain=k, idx=j, score=a,
                                     purity=purity(s[a], kn), auroc=100 * float(roc_auc_score(kn, s[a]))))
            print(f"{bench} s{seed} {st}", file=sys.stderr, flush=True)
    return pd.DataFrame(rows)


def main():
    d = collect()
    d.to_json(LOG / "diag_route.json", orient="records")
    w = d.pivot_table(index=["bench", "seed", "stream", "domain", "idx"], columns="score", values=["purity", "auroc"])
    P = print
    P("# D-ROUTE (frozen with PILOT_TRIADE_FCLW), RTX 3060 stored logits, descriptive\n")
    P("Purity = share of known samples among the top-k scores of each batch of 64, k = known count in that batch.\n")
    res = {}
    P("| set | comparison | mean d purity (pp) | CI95 | wins | mean d AUROC |"); P("|---|---|---|---|---|---|")
    for bench, lab in (("imagenet_c", "IN-C s1-3"), ("laion_c", "LAION-C s1-3")):
        x = w.loc[bench]
        for a in ("F", "D"):
            diff = x[("purity", a)] - x[("purity", "V")]
            cl = [f"{s}|{t}" for s, t in zip(diff.index.get_level_values("seed"), diff.index.get_level_values("stream"))]
            u = diff.groupby(level=["stream", "domain"]).mean()
            ua = (x[("auroc", a)] - x[("auroc", "V")]).groupby(level=["stream", "domain"]).mean()
            ci = boot_ci(diff.values, cl)
            r = res[(bench, a)] = dict(d=float(u.mean()), lo=float(ci[0]), hi=float(ci[1]), wins=int((u > 0).sum()), n=len(u))
            P(f"| {lab} | {a} - V | {r['d']:+.2f} | [{r['lo']:+.2f}, {r['hi']:+.2f}] | {r['wins']}/{r['n']} | {ua.mean():+.2f} |")
    P("\n## Per stream, mean purity V / D / F (pp)\n")
    P("| bench | stream | V | D | F | F - V |"); P("|---|---|---|---|---|---|")
    for bench in ("imagenet_c", "laion_c"):
        for st in ST:
            x = w.loc[bench]; x = x[x.index.get_level_values("stream") == st]["purity"]
            P(f"| {bench} | {st} | {x['V'].mean():.2f} | {x['D'].mean():.2f} | {x['F'].mean():.2f} | {(x['F'] - x['V']).mean():+.2f} |")
    P("\n## Drift over the IN-C stream (domain index; mean over streams and seeds)\n")
    x = w.loc["imagenet_c"]["purity"].groupby(level="idx").mean()
    P("| domain idx | V | D | F | D - V |"); P("|---|---|---|---|---|")
    for i, r in x.iterrows():
        P(f"| {i} | {r['V']:.2f} | {r['D']:.2f} | {r['F']:.2f} | {r['D'] - r['V']:+.2f} |")
    first, last = x.loc[0:4], x.loc[10:14]
    P(f"\nD - V: first 5 domains {(first['D'] - first['V']).mean():+.2f}, last 5 domains {(last['D'] - last['V']).mean():+.2f} "
      "(domain index is confounded with corruption type; read as a trend, not a test)")
    R1 = res[("imagenet_c", "F")]["d"] >= 2.0 and res[("imagenet_c", "F")]["lo"] > 0
    R2 = res[("laion_c", "F")]["d"] >= 0
    P(f"\n## Rule\n- R1 IN-C purity(F) - purity(V) {res[('imagenet_c', 'F')]['d']:+.2f} CI lo {res[('imagenet_c', 'F')]['lo']:+.2f}: "
      f"{'pass' if R1 else 'fail'} (>= +2.0, CI lo > 0)")
    P(f"- R2 LAION purity(F) - purity(V) {res[('laion_c', 'F')]['d']:+.2f}: {'pass' if R2 else 'fail'} (>= 0)")
    P(f"\n**{'WORTH A GPU SPEC (D-guided routing)' if R1 and R2 else 'DROP D-guided routing'}**")
    json.dump({f"{b}|{a}": r for (b, a), r in res.items()}, open(LOG / "diag_route_summary.json", "w"), indent=1)


if __name__ == "__main__":
    main()
