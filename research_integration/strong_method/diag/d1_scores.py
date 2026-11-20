"""D1: AUROC of the geometric support score s(x) (prompt-free CLS kNN to source bank) vs entropy, and rank fusion. CPU, existing outputs."""
import numpy as np
from pathlib import Path
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
R=Path(__file__).resolve().parents[2]
B=R/"geo_add/runs/main/places365/ADD"
res=[]
for d in sorted(p.name for p in B.iterdir() if p.is_dir()):
    o=np.load(B/d/"outputs.npz"); k=o["labels"]>=0; s=o["support"]; e=o["negent"]
    # within-batch z-scoring is label-free and causal; use per-batch ranks to remove domain drift
    nb=len(s)//64; bs=np.repeat(np.arange(nb),64)[:len(s)]
    def zb(x):
        out=np.empty_like(x,dtype=float)
        for b in range(nb):
            m=bs==b; v=x[m]; out[m]=(v-v.mean())/(v.std()+1e-8)
        return out
    r={"d":d[3:]}
    r["ent"]=roc_auc_score(k,e); r["s"]=roc_auc_score(k,s)
    for w in (0.25,0.5,0.75):
        r[f"fz{w}"]=roc_auc_score(k,w*zb(s)+(1-w)*zb(e))
    res.append(r)
    print(f"{r['d'][:16]:16s} ent {100*r['ent']:.1f}  s {100*r['s']:.1f}  fuse.25 {100*r['fz0.25']:.1f} .5 {100*r['fz0.5']:.1f} .75 {100*r['fz0.75']:.1f}")
for key in res[0]:
    if key!="d": print(key, "%.2f"%(100*np.mean([r[key] for r in res])))
