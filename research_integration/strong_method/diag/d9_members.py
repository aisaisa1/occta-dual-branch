"""D9: generic exact recombination. Members: A0 (P1 cache), <arm> (main tag), s<k> (A0 seed k), all/<arm>.
usage: d9_members.py "PRED1+PRED2" "SCORE1+SCORE2" [...more pairs]"""
import sys, numpy as np
from pathlib import Path
from sklearn.metrics import roc_auc_score
P1=Path("E:/DOCO_PREPROCESSING/FULL_TABLE1_CLEAN/P1/places365/domains"); D=sorted(p.name for p in P1.iterdir())
R=Path("E:/DOCO_SM/runs")
def path(m,d):
    if m.startswith("s") and m[1:].isdigit(): return R/f"seed{m[1:]}"/"places365"/"A0"/d/"outputs.npz"
    return R/"main"/"places365"/m/d/"outputs.npz"
def logits(m,d): return np.load(P1/d/"samples.npz")["logits"] if m=="A0" else np.load(path(m,d))["logits"].astype(np.float32)
def sm(l): l=l-l.max(1,keepdims=True); p=np.exp(l); return p/p.sum(1,keepdims=True)
def lse(l): m=l.max(1); return m+np.log(np.exp(l-m[:,None]).sum(1))
pairs=[(a.split("+"),b.split("+")) for a,b in zip(sys.argv[1::2],sys.argv[2::2])]
mem={m for p,s in pairs for m in p+s}
n=min(sum((P1/d).is_dir() and (m=="A0" or path(m,d).is_file()) for d in D) for m in mem)
out={}
for d in D[:n]:
    z=np.load(P1/d/"samples.npz"); y=z["labels"]; k=y>=0; L={m:logits(m,d) for m in mem}
    b=(L["A0"].argmax(1)[k]==y[k]).mean() if "A0" in L else None
    for p,s in pairs:
        a=((sum(sm(L[m]) for m in p)/len(p)).argmax(1)[k]==y[k]).mean()
        ue=roc_auc_score(k,lse(sum(L[m] for m in s)/len(s)))
        pe=sum(sm(L[m]) for m in s)/len(s); un=roc_auc_score(k,(pe*np.log(pe+1e-12)).sum(1))
        out.setdefault(("+".join(p),"+".join(s)),[]).append((a,ue,2*a*ue/(a+ue),un,2*a*un/(a+un)))
print("domains",n)
for (p,s),v in out.items():
    m=100*np.array(v).mean(0)
    print(f"pred {p:22s} score {s:14s} ACC {m[0]:.2f} | energy AUC {m[1]:.2f} H {m[2]:.2f} | entropy AUC {m[3]:.2f} H {m[4]:.2f}")
