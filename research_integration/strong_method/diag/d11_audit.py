"""D11 audit of VRDD components on Places (exact CPU recombination). VRDD-s1 = pred mean prob {A0,s2,s3}, score energy A0_ALL."""
import numpy as np
from pathlib import Path
from sklearn.metrics import roc_auc_score
P1=Path("E:/DOCO_PREPROCESSING/FULL_TABLE1_CLEAN/P1/places365/domains"); D=sorted(p.name for p in P1.iterdir()); R=Path("E:/DOCO_SM/runs")
def lg(m,d):
    if m=="A0": return np.load(P1/d/"samples.npz")["logits"].astype(np.float32)
    tag,arm=m.split(":"); return np.load(R/tag/"places365"/arm/d/"outputs.npz")["logits"].astype(np.float32)
def sm(l): l=l-l.max(1,keepdims=True); p=np.exp(l); return p/p.sum(1,keepdims=True)
def lse(l): m=l.max(1); return m+np.log(np.exp(l-m[:,None]).sum(1))
def ne(l): p=sm(l); return (p*np.log(p+1e-12)).sum(1)
CLS=["A0","seed2:A0","seed3:A0"]
print("dom               dACC  dAUC(ALL-en vs A0-ent) | A0 ACC adm/rej  ens ACC adm/rej | ACC 1st/3rd third A0 -> ens | AUC A0-en ALL-en")
rows=[]
for i,d in enumerate(D):
    z=np.load(P1/d/"samples.npz"); y=z["labels"]; k=y>=0; adm=z["native_routing_mask"].astype(bool); bi=z["batch_idx"]
    L={m:lg(m,d) for m in CLS+["main:A0_ALL"]}
    pe=sum(sm(L[m]) for m in CLS)/3; pv=pe.argmax(1); p0=L["A0"].argmax(1)
    c0=(p0==y); ce=(pv==y)
    a0=c0[k].mean(); ae=ce[k].mean(); u0=roc_auc_score(k,ne(L["A0"])); ua=roc_auc_score(k,lse(L["main:A0_ALL"])); u0e=roc_auc_score(k,lse(L["A0"]))
    nb=bi.max()+1; t1=bi<nb/3; t3=bi>=2*nb/3
    r=(100*(ae-a0),100*(ua-u0),100*c0[k&adm].mean(),100*c0[k&~adm].mean(),100*ce[k&adm].mean(),100*ce[k&~adm].mean(),
       100*c0[k&t1].mean(),100*c0[k&t3].mean(),100*ce[k&t1].mean(),100*ce[k&t3].mean(),100*u0e,100*ua)
    rows.append(r)
    print(f"{d[3:][:16]:16s} {r[0]:+5.2f} {r[1]:+6.2f} | {r[2]:5.1f}/{r[3]:5.1f}  {r[4]:5.1f}/{r[5]:5.1f} | {r[6]:5.1f}/{r[7]:5.1f} -> {r[8]:5.1f}/{r[9]:5.1f} | {r[10]:5.1f} {r[11]:5.1f}")
m=np.array(rows).mean(0)
print(f"{'MACRO':16s} {m[0]:+5.2f} {m[1]:+6.2f} | {m[2]:5.1f}/{m[3]:5.1f}  {m[4]:5.1f}/{m[5]:5.1f} | {m[6]:5.1f}/{m[7]:5.1f} -> {m[8]:5.1f}/{m[9]:5.1f} | {m[10]:5.1f} {m[11]:5.1f}")
x=np.arange(15); print("trend over stream (slope pp/domain): dACC %.3f  dAUC %.3f"%(np.polyfit(x,[r[0] for r in rows],1)[0],np.polyfit(x,[r[1] for r in rows],1)[0]))
