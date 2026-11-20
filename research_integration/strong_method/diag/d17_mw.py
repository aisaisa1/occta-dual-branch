"""D17: MW detection arms vs uniform counterparts: energy AUROC per domain, and norm mechanism (feature norm ratio unk/known)."""
import numpy as np, sys
from pathlib import Path
from sklearn.metrics import roc_auc_score
R=Path("E:/DOCO_SM/runs/main/places365"); D=sorted(p.name for p in Path("E:/DOCO_PREPROCESSING/FULL_TABLE1_CLEAN/P1/places365/domains").iterdir())
def lse(l): m=l.max(1); return m+np.log(np.exp(l-m[:,None]).sum(1))
pairs=[("POMW_ALL","PO_LR_ALL"),("MW_ALL","A0_ALL")]
for a,b in pairs:
    va=[];vb=[]
    for d in D:
        f=R/a/d/"outputs.npz"
        if not f.is_file(): break
        o=np.load(f); k=o["labels"]>=0
        va.append(roc_auc_score(k,lse(o["logits"].astype(np.float32)))); vb.append(roc_auc_score(k,lse(np.load(R/b/d/"outputs.npz")["logits"].astype(np.float32))))
    if va: print(f"{a} vs {b}: {len(va)} domains  AUROC {100*np.mean(va):.2f} vs {100*np.mean(vb):.2f} ({100*(np.mean(va)-np.mean(vb)):+.2f}), wins {sum(x>y for x,y in zip(va,vb))}/{len(va)}")
