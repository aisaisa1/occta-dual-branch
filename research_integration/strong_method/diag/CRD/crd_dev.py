"""CRD-DEV per PROTOCOL_CRD_DEV.md (frozen 78524c9). CPU, read-only. Places365 decides; SSB-Hard descriptive."""
import glob, json, os
import numpy as np
from sklearn.metrics import roc_auc_score
R = "E:/DOCO_SM/runs"; TAGS = ["main", "seed2", "seed3"]; OUT = os.path.dirname(os.path.abspath(__file__))
def lse(l):
    l = l.astype(np.float64); m = l.max(1); return m + np.log(np.exp(l - m[:, None]).sum(1))
def zs(x): return (x - x.mean()) / (x.std() + 1e-8)
VAR = ["B=E_d", "S1=E_d-E_c", "S2=-|zc-zd|", "S3=zs(E_d)+zs(E_d-E_c)", "E_c", "(E_c+E_d)/2"]
res = {}
for st in ["places365", "ssb_hard"]:
    res[st] = {}
    for tag in TAGS:
        per = {v: [] for v in VAR}
        for d in sorted(glob.glob(f"{R}/{tag}/{st}/PO_LR/*"))[:15]:
            k = os.path.basename(d)
            o1 = np.load(f"{d}/outputs.npz"); o2 = np.load(f"{R}/{tag}/{st}/PO_LR_ALL/{k}/outputs.npz")
            y = o1["labels"]; assert (o2["labels"] == y).all(); kn = y >= 0
            zc, zd = o1["logits"].astype(np.float64), o2["logits"].astype(np.float64)
            ec, ed = lse(zc), lse(zd)
            s = {"B=E_d": ed, "S1=E_d-E_c": ed - ec, "S2=-|zc-zd|": -np.linalg.norm(zc - zd, axis=1),
                 "S3=zs(E_d)+zs(E_d-E_c)": zs(ed) + zs(ed - ec), "E_c": ec, "(E_c+E_d)/2": (ec + ed) / 2}
            for v in VAR: per[v].append(100 * roc_auc_score(kn, s[v]))
        res[st][tag] = {v: float(np.mean(per[v])) for v in VAR}
L = ["# CRD-DEV result (PROTOCOL_CRD_DEV.md, frozen 78524c9)", ""]
for st in res:
    L += [f"## {st} ({'DECISION' if st=='places365' else 'descriptive'})", "", "| score | " + " | ".join(TAGS) + " | mean | Δ vs B (per seed) |", "|---|---|---|---|---|---|"]
    for v in VAR:
        a = [res[st][t][v] for t in TAGS]; dl = [res[st][t][v] - res[st][t]["B=E_d"] for t in TAGS]
        L.append(f"| {v} | " + " | ".join(f"{x:.2f}" for x in a) + f" | {np.mean(a):.2f} | " + ", ".join(f"{x:+.2f}" for x in dl) + " |")
    L.append("")
P = res["places365"]; passed = [v for v in VAR[1:4] if all(P[t][v] >= P[t]["B=E_d"] + 1.0 for t in TAGS)]
L += [f"**Decision (S1-S3, pass = >= B + 1.0 on all 3 seeds, Places365):** {'PASS: ' + ', '.join(passed) if passed else 'FAIL (no variant passes)'}"]
open(f"{OUT}/CRD_DEV_RESULT.md", "w", encoding="utf-8").write("\n".join(L)); json.dump(res, open(f"{OUT}/crd_dev.json", "w"), indent=1)
print("\n".join(L))
