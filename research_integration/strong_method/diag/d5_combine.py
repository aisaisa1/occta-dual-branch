"""D5: exact CPU recombination of independent paths: A0 (P1 cache logits) with an SM arm that saved logits.
pred options: A0, arm, prob-avg; score options: A0 negent, arm negent, negent of prob-avg, energy of arm."""
import sys, numpy as np
from pathlib import Path
from sklearn.metrics import roc_auc_score
P1=Path("E:/DOCO_PREPROCESSING/FULL_TABLE1_CLEAN/P1/places365/domains"); RUNS=Path("E:/DOCO_SM/runs/main/places365")
arm=sys.argv[1]; D=sorted(p.name for p in P1.iterdir())
def sm(l): l=l-l.max(1,keepdims=True); p=np.exp(l); return p/p.sum(1,keepdims=True)
def ne_p(p): return (p*np.log(p+1e-12)).sum(1)
def lse(l): m=l.max(1); return m+np.log(np.exp(l-m[:,None]).sum(1))
res={}
for d in D:
    f=RUNS/arm/d/"outputs.npz"
    if not f.is_file(): break
    o=np.load(f); la=o["logits"].astype(np.float32); z=np.load(P1/d/"samples.npz"); l0=z["logits"]; y=z["labels"]; assert (y==o["labels"]).all(); k=y>=0
    p0,pa=sm(l0),sm(la); pe=(p0+pa)/2
    preds={"A0":p0.argmax(1),"arm":pa.argmax(1),"avg":pe.argmax(1)}
    scores={"A0":ne_p(p0),"arm":ne_p(pa),"avg":ne_p(pe),"arm_energy":lse(la)}
    for pn,pr in preds.items():
        a=(pr[k]==y[k]).mean()
        for sn,sc in scores.items():
            u=roc_auc_score(k,sc); res.setdefault((pn,sn),[]).append((a,u,2*a*u/(a+u)))
    base=(preds["A0"][k]==y[k]).mean(), roc_auc_score(k,scores["A0"])
    res.setdefault(("base",""),[]).append((base[0],base[1],2*base[0]*base[1]/sum(base)))
b=100*np.array(res[("base","")]).mean(0); n=len(res[("base","")])
print(f"{arm}: {n} domains; A0 ACC {b[0]:.2f} AUC {b[1]:.2f} H {b[2]:.2f}")
for (pn,sn),v in res.items():
    if pn=="base": continue
    m=100*np.array(v).mean(0); hp=sum(x[2]>y_[2] for x,y_ in zip(v,res[("base","")]))
    print(f"pred={pn:4s} score={sn:10s} ACC {m[0]:.2f} ({m[0]-b[0]:+.2f}) AUC {m[1]:.2f} ({m[1]-b[1]:+.2f}) H {m[2]:.2f} ({m[2]-b[2]:+.2f}) Hpos {hp}/{n}")
