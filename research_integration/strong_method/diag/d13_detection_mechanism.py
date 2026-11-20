"""D13: why does adapting on all images (A0_ALL) separate unknowns? Energy distributions and feature geometry
(features via exact pinv(W)) for known vs unknown, A0 vs A0_ALL. CPU."""
import numpy as np
from pathlib import Path
R=Path(__file__).resolve().parents[2]
g=np.load(R/"cgdc_mob/results/G1_SOURCE_FROZEN.npz"); W=g["W"].astype(np.float64); b=g["b"].astype(np.float64); Pi=np.linalg.pinv(W)
m=g["m"].astype(np.float64); m=m.T if m.shape[0]==768 else m; mu_s=m.mean(0)
P1=Path("E:/DOCO_PREPROCESSING/FULL_TABLE1_CLEAN/P1/places365/domains"); D=sorted(p.name for p in P1.iterdir()); RR=Path("E:/DOCO_SM/runs")
def lse(l): mx=l.max(1); return mx+np.log(np.exp(l-mx[:,None]).sum(1))
rows=[]
for d in D:
    z=np.load(P1/d/"samples.npz"); k=z["labels"]>=0
    for nm,l in (("A0",z["logits"].astype(np.float64)),("ALL",np.load(RR/"main/places365/A0_ALL"/d/"outputs.npz")["logits"].astype(np.float64))):
        e=lse(l); F=(l-b)@Pi.T
        dprime=(e[k].mean()-e[~k].mean())/np.sqrt(0.5*(e[k].var()+e[~k].var()))
        nk=np.linalg.norm(F[k],axis=1).mean(); nu=np.linalg.norm(F[~k],axis=1).mean()
        cos_k=np.mean((F[k]/np.linalg.norm(F[k],axis=1,keepdims=True))@(W/np.linalg.norm(W,axis=1,keepdims=True)).T.max(0)) if False else None
        mk=(np.max(F[k]@(W/np.linalg.norm(W,axis=1,keepdims=True)).T,1)/np.linalg.norm(F[k],axis=1)).mean()
        mu=(np.max(F[~k]@(W/np.linalg.norm(W,axis=1,keepdims=True)).T,1)/np.linalg.norm(F[~k],axis=1)).mean()
        rows.append((nm,e[k].mean(),e[~k].mean(),dprime,nk,nu,mk,mu,np.linalg.norm(F[k].mean(0)-mu_s),np.linalg.norm(F[~k].mean(0)-mu_s)))
for nm in ("A0","ALL"):
    a=np.array([r[1:] for r in rows if r[0]==nm]).mean(0)
    print(f"{nm:4s} energy known {a[0]:6.2f} unknown {a[1]:6.2f} d' {a[2]:.3f} | feat norm known {a[3]:.2f} unk {a[4]:.2f} | max-cos-to-class known {a[5]:.3f} unk {a[6]:.3f} | mean-gap to source known {a[7]:.2f} unk {a[8]:.2f}")
