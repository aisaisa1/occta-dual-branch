"""D4: exact CPU evaluation of decoupled detection (C3): prediction from path c, OOD score from path d.
Paths are independent processes, so combining saved outputs equals running both in one process."""
import numpy as np
from pathlib import Path
from sklearn.metrics import roc_auc_score
R=Path(__file__).resolve().parents[2]
P1=Path("E:/DOCO_PREPROCESSING/FULL_TABLE1_CLEAN/P1/places365/domains"); D=sorted(p.name for p in P1.iterdir())
def ne(l):
    l=l-l.max(1,keepdims=True); p=np.exp(l); p/=p.sum(1,keepdims=True); return (p*np.log(p+1e-12)).sum(1)
def load(arm,d):
    if arm=="A0":
        z=np.load(P1/d/"samples.npz"); return z["logits"].argmax(1), ne(z["logits"]), z["labels"]
    base={"ALL":"known_recovery/runs/main/places365/ALL","ADD":"geo_add/runs/main/places365/ADD","ADD_RAND":"geo_add/runs/main/places365/ADD_RAND"}[arm]
    o=np.load(R/base/d/"outputs.npz"); return o["pred"],o["negent"],o["labels"]
for c,dd in [("A0","A0"),("A0","ALL"),("A0","ADD"),("ADD","ALL"),("A0","ADD_RAND")]:
    r=[]
    for d in D:
        pc,_,y=load(c,d); _,sd,y2=load(dd,d); assert (y==y2).all(); k=y>=0
        a=(pc[k]==y[k]).mean(); u=roc_auc_score(k,sd); r.append((a,u,2*a*u/(a+u)))
    r=100*np.array(r); m=r.mean(0)
    print(f"pred={c:4s} score={dd:8s} ACC {m[0]:.2f} AUC {m[1]:.2f} H {m[2]:.2f}  dH {m[2]-72.16:+.2f}")
