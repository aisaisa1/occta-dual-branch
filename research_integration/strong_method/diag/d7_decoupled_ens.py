"""D7: decoupled ensemble (exact CPU recombination): prediction = argmax mean prob over set P; score = energy of mean
logit (or neg. entropy of mean prob) over set S. All subsets of available members are enumerated (DEV selection on Places;
selection itself must be validated on held-out streams/seeds)."""
import itertools, sys, numpy as np
from pathlib import Path
from sklearn.metrics import roc_auc_score
P1=Path("E:/DOCO_PREPROCESSING/FULL_TABLE1_CLEAN/P1/places365/domains"); RUNS=Path("E:/DOCO_SM/runs/main/places365")
D=sorted(p.name for p in P1.iterdir())
def sm(l): l=l-l.max(1,keepdims=True); p=np.exp(l); return p/p.sum(1,keepdims=True)
def lse(l): m=l.max(1); return m+np.log(np.exp(l-m[:,None]).sum(1))
want=sys.argv[1:] or ["PO","ML","SS","A0_ALL"]
arms=[a for a in want if (RUNS/a/D[0]/"outputs.npz").is_file()]
n=min(sum((RUNS/a/d/"outputs.npz").is_file() for d in D) for a in arms)
names=["A0"]+arms; subsets=[c for r in range(1,len(names)+1) for c in itertools.combinations(names,r)]
A={}; U={}
for d in D[:n]:
    z=np.load(P1/d/"samples.npz"); y=z["labels"]; k=y>=0
    L={"A0":z["logits"].astype(np.float32)}; L.update({a:np.load(RUNS/a/d/"outputs.npz")["logits"].astype(np.float32) for a in arms})
    Pr={a:sm(l) for a,l in L.items()}
    for c in subsets:
        A.setdefault(c,[]).append(((sum(Pr[a] for a in c)/len(c)).argmax(1)[k]==y[k]).mean())
        U.setdefault(c,[]).append(roc_auc_score(k,lse(sum(L[a] for a in c)/len(c))))
acc={c:100*np.mean(v) for c,v in A.items()}; 
H=lambda a,u:2*a*u/(a+u)
rows=[]
for p in subsets:
    for s in subsets:
        h=100*np.mean([H(a,u) for a,u in zip(A[p],U[s])])
        rows.append((h,acc[p],100*np.mean(U[s]),p,s))
rows.sort(reverse=True)
base=100*np.mean([H(a,u) for a,u in zip(A[("A0",)],U[("A0",)])])
print(f"domains {n}; A0-energy H {base:.2f}")
for h,a,u,p,s in rows[:8]:
    print(f"H {h:.2f} (+{h-base:.2f} vs A0-energy) ACC {a:.2f} AUC {u:.2f} | pred {'+'.join(p)} | score {'+'.join(s)}")
