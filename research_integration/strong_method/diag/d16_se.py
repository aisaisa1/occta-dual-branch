"""D16: self-ensemble readouts (POLRSE): ACC of PO_LR output alone vs mean softmax with internal heads (S={3,4} frozen rule,
plus descriptive subsets). Trajectory equals PO_LR seed 1 (checked: logits equal)."""
import numpy as np, itertools
from pathlib import Path
R=Path("E:/DOCO_SM/runs/main/places365"); D=sorted(p.name for p in Path("E:/DOCO_PREPROCESSING/FULL_TABLE1_CLEAN/P1/places365/domains").iterdir())
def sm(l): l=l-l.max(1,keepdims=True); p=np.exp(l); return p/p.sum(1,keepdims=True)
sets={"final only":[],"S={3,4}+final (frozen rule)":[3,4],"{11}+final":[11],"{10,11}+final":[10,11],"{9,10,11}+final":[9,10,11],"{6..11}+final":list(range(6,12))}
res={}; n=0; same=True
for d in D:
    f=R/"POLRSE"/d/"outputs.npz"
    if not f.is_file(): break
    n+=1; o=np.load(f); y=o["labels"]; k=y>=0; L=o["logits"].astype(np.float32)
    same&=np.array_equal(o["pred"],np.load(R/"PO_LR"/d/"outputs.npz")["pred"])
    for nm,ls in sets.items():
        pe=(sm(L)+sum(sm(o[f"logits_L{l}"].astype(np.float32)) for l in ls))/(1+len(ls))
        res.setdefault(nm,[]).append((pe.argmax(1)[k]==y[k]).mean())
    for l in range(1,12): res.setdefault(f"head L{l} alone",[]).append((o[f"logits_L{l}"].argmax(1)[k]==y[k]).mean())
print("domains",n,"trajectory pred equal to PO_LR:",same)
b=np.mean(res["final only"])
for nm,v in res.items(): print(f"{nm:28s} ACC {100*np.mean(v):.2f} ({100*(np.mean(v)-b):+.2f})")
