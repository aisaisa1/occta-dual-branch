"""D18: held-out stream evaluation of VRDD-PO K1 (PO_LR s1 + PO_LR_ALL s1, energy) vs DOCO+P1 seed 1 (entropy) and DOCO-energy."""
import sys, numpy as np
from pathlib import Path
from sklearn.metrics import roc_auc_score
def sm(l): l=l-l.max(1,keepdims=True); p=np.exp(l); return p/p.sum(1,keepdims=True)
def lse(l): m=l.max(1); return m+np.log(np.exp(l-m[:,None]).sum(1))
def ne(l): p=sm(l); return (p*np.log(p+1e-12)).sum(1)
for st in (sys.argv[1:] or ["textures"]):
    P1=Path(f"E:/DOCO_PREPROCESSING/FULL_TABLE1_CLEAN/P1/{st}/domains"); D=sorted(p.name for p in P1.iterdir()); R=Path("E:/DOCO_SM/runs/main")/st
    rows=[]
    for d in D:
        z=np.load(P1/d/"samples.npz"); y=z["labels"]; k=y>=0; L0=z["logits"]
        Lp=np.load(R/"PO_LR"/d/"outputs.npz")["logits"].astype(np.float32); La=np.load(R/"PO_LR_ALL"/d/"outputs.npz")["logits"].astype(np.float32)
        a0=(L0.argmax(1)[k]==y[k]).mean(); u0=roc_auc_score(k,ne(L0)); u0e=roc_auc_score(k,lse(L0))
        a1=(Lp.argmax(1)[k]==y[k]).mean(); u1=roc_auc_score(k,lse(La))
        H=lambda a,u:2*a*u/(a+u)
        rows.append((a0,u0,H(a0,u0),u0e,H(a0,u0e),a1,u1,H(a1,u1)))
    r=100*np.array(rows); m=r.mean(0)
    print(f"{st}: DOCO ACC {m[0]:.2f} AUC {m[1]:.2f} H {m[2]:.2f} | DOCO-energy AUC {m[3]:.2f} H {m[4]:.2f} | VRDD-PO K1 ACC {m[5]:.2f} AUC {m[6]:.2f} H {m[7]:.2f} | dACC {m[5]-m[0]:+.2f} dAUC {m[6]-m[1]:+.2f} dH {m[7]-m[2]:+.2f} | H pos {(r[:,7]>r[:,2]).sum()}/15")
