"""D6: K-member probability ensembles of independently adapted paths (exact CPU recombination)."""
import itertools, numpy as np
from pathlib import Path
from sklearn.metrics import roc_auc_score
P1=Path("E:/DOCO_PREPROCESSING/FULL_TABLE1_CLEAN/P1/places365/domains"); RUNS=Path("E:/DOCO_SM/runs/main/places365")
D=sorted(p.name for p in P1.iterdir())
def sm(l): l=l-l.max(1,keepdims=True); p=np.exp(l); return p/p.sum(1,keepdims=True)
def lse(l): m=l.max(1); return m+np.log(np.exp(l-m[:,None]).sum(1))
import sys
want=sys.argv[1:] or ["PO","ML","PO_ML","SS","A0_ALL"]
arms=[a for a in want if (RUNS/a/D[0]/"outputs.npz").is_file()]
n=min(sum((RUNS/a/d/"outputs.npz").is_file() for d in D) for a in arms)
print("domains",n,"arms",arms)
acc={}
for d in D[:n]:
    z=np.load(P1/d/"samples.npz"); y=z["labels"]; k=y>=0
    L={"A0":z["logits"].astype(np.float32)}; L.update({a:np.load(RUNS/a/d/"outputs.npz")["logits"].astype(np.float32) for a in arms})
    P={a:sm(l) for a,l in L.items()}
    for r in range(1,len(L)+1):
        for c in itertools.combinations(L,r):
            pe=sum(P[a] for a in c)/len(c); a_=(pe.argmax(1)[k]==y[k]).mean()
            le=sum(L[a] for a in c)/len(c)
            for sn,s in (("ent",(pe*np.log(pe+1e-12)).sum(1)),("energy_mean_logit",lse(le))):
                u=roc_auc_score(k,s); acc.setdefault((c,sn),[]).append((a_,u,2*a_*u/(a_+u)))
b=100*np.array(acc[(("A0",),"ent")]).mean(0)
for key,v in sorted(acc.items(),key=lambda kv:-np.mean([x[2] for x in kv[1]])):
    m=100*np.array(v).mean(0); print(f"{'+'.join(key[0]):16s} {key[1]:18s} ACC {m[0]:.2f} ({m[0]-b[0]:+.2f}) AUC {m[1]:.2f} ({m[1]-b[1]:+.2f}) H {m[2]:.2f} ({m[2]-b[2]:+.2f})")
