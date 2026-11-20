"""D8: ACC ceilings across members: any-member-correct (oracle), majority, mean-prob ensemble; pairwise error correlation."""
import numpy as np
from pathlib import Path
P1=Path("E:/DOCO_PREPROCESSING/FULL_TABLE1_CLEAN/P1/places365/domains"); RUNS=Path("E:/DOCO_SM/runs/main/places365")
D=sorted(p.name for p in P1.iterdir()); M=["PO","ML","SS","A0_ALL"]
def sm(l): l=l-l.max(1,keepdims=True); p=np.exp(l); return p/p.sum(1,keepdims=True)
res={"any4":[], "any_noALL":[], "ens":[], "A0":[], "top5_ens":[]}; agree=[]
for d in D:
    z=np.load(P1/d/"samples.npz"); y=z["labels"]; k=y>=0
    L={"A0":z["logits"]}; L.update({a:np.load(RUNS/a/d/"outputs.npz")["logits"].astype(np.float32) for a in M})
    C={a:(l.argmax(1)==y)[k] for a,l in L.items()}
    res["A0"].append(C["A0"].mean())
    res["any4"].append(np.any([C[a] for a in L],0).mean())
    res["any_noALL"].append(np.any([C[a] for a in ("A0","PO","ML","SS")],0).mean())
    pe=sum(sm(L[a]) for a in ("A0","PO","ML","SS"))/4
    res["ens"].append((pe.argmax(1)[k]==y[k]).mean())
    res["top5_ens"].append((np.argsort(-pe[k],1)[:,:5]==y[k][:,None]).any(1).mean())
    agree.append(np.mean([(L["A0"].argmax(1)==L[a].argmax(1))[k].mean() for a in ("PO","ML","SS")]))
for kk,v in res.items(): print(f"{kk:10s} {100*np.mean(v):.2f}")
print("mean prediction agreement A0 vs PO/ML/SS (knowns): %.3f"%np.mean(agree))
