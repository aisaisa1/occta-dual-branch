"""D15: class-agnostic detection scores on the detection path (OLN-style principle): feature norm vs energy vs max-cos,
from exact features f = pinv(W)(logits-b). CPU."""
import numpy as np
from pathlib import Path
from sklearn.metrics import roc_auc_score
R=Path(__file__).resolve().parents[2]
g=np.load(R/"cgdc_mob/results/G1_SOURCE_FROZEN.npz"); W=g["W"].astype(np.float64); b=g["b"].astype(np.float64); Pi=np.linalg.pinv(W)
Wn=W/np.linalg.norm(W,axis=1,keepdims=True)
P1=Path("E:/DOCO_PREPROCESSING/FULL_TABLE1_CLEAN/P1/places365/domains"); D=sorted(p.name for p in P1.iterdir()); RR=Path("E:/DOCO_SM/runs/main/places365")
def lse(l): m=l.max(1); return m+np.log(np.exp(l-m[:,None]).sum(1))
def zb(x,bi):
    o=np.empty_like(x)
    for q in np.unique(bi): m=bi==q; o[m]=(x[m]-x[m].mean())/(x[m].std()+1e-8)
    return o
res={}
for d in D:
    z=np.load(P1/d/"samples.npz"); k=z["labels"]>=0; bi=z["batch_idx"]
    for path,l in (("A0",z["logits"].astype(np.float64)),("ALL",np.load(RR/"A0_ALL"/d/"outputs.npz")["logits"].astype(np.float64))):
        F=(l-b)@Pi.T; nrm=np.linalg.norm(F,axis=1); mc=(F@Wn.T).max(1)/nrm; e=lse(l)
        for nm,s in (("energy",e),("feat_norm",nrm),("max_cos",mc),("norm*maxcos",nrm*mc),("z(norm)+z(energy)",zb(nrm,bi)+zb(e,bi))):
            res.setdefault((path,nm),[]).append(roc_auc_score(k,s))
for (p,nm),v in res.items(): print(f"{p:4s} {nm:20s} AUROC {100*np.mean(v):.2f}")
