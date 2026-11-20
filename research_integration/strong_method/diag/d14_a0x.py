"""D14: A0X single-trajectory variants (exact): DOCO output vs EMA-averaged prompt logits vs flip TTA; scores entropy/energy."""
import numpy as np
from pathlib import Path
from sklearn.metrics import roc_auc_score
R=Path("E:/DOCO_SM/runs/main/places365"); D=sorted(p.name for p in Path("E:/DOCO_PREPROCESSING/FULL_TABLE1_CLEAN/P1/places365/domains").iterdir())
def sm(l): l=l-l.max(1,keepdims=True); p=np.exp(l); return p/p.sum(1,keepdims=True)
def lse(l): m=l.max(1); return m+np.log(np.exp(l-m[:,None]).sum(1))
res={}; n=0
for d in D:
    f=R/"A0X"/d/"outputs.npz"
    if not f.is_file(): break
    n+=1; o=np.load(f); y=o["labels"]; k=y>=0; L={kk:o[kk].astype(np.float32) for kk in o.files if kk.startswith("logits")}
    la=np.load(R/"A0_ALL"/d/"outputs.npz")["logits"].astype(np.float32)
    cands={"DOCO":[L["logits"]],"ema0.5":[L["logits_ema0.5"]],"ema0.9":[L["logits_ema0.9"]],"ema0.97":[L["logits_ema0.97"]],
           "DOCO+flip":[L["logits"],L["logits_flip"]],"ema0.9+flip":[L["logits_ema0.9"],L["logits_flip"]],
           "DOCO+ema0.9":[L["logits"],L["logits_ema0.9"]],"DOCO+ema0.9+flip":[L["logits"],L["logits_ema0.9"],L["logits_flip"]]}
    for nm,ls in cands.items():
        pe=sum(sm(l) for l in ls)/len(ls); a=(pe.argmax(1)[k]==y[k]).mean()
        ue=roc_auc_score(k,lse(sum(ls)/len(ls))); ud=roc_auc_score(k,lse(la))
        res.setdefault(nm,[]).append((a,ue,2*a*ue/(a+ue),2*a*ud/(a+ud)))
print("domains",n)
b=np.array(res["DOCO"]).mean(0)
for nm,v in res.items():
    m=100*np.array(v).mean(0); print(f"{nm:18s} ACC {m[0]:.2f} ({m[0]-100*b[0]:+.2f}) | own-energy AUC {m[1]:.2f} H {m[2]:.2f} | with A0_ALL score H {m[3]:.2f}")
