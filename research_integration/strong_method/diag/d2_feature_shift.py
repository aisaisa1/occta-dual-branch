"""D2: causal closed-form feature correction before the linear head, simulated on cached DOCO+P1 (A0) outputs.
f = pinv(W)(logits-b) (exact). Source stats from G1 raw per-class means m and variances v (clean ImageNet source).
f' = mu_s + (f - mu_t) * scale ; mu_t/var_t = EMA over batches (no reset across domains) of a weighted batch estimate.
Labels used only for metrics."""
import sys, numpy as np
from pathlib import Path
from sklearn.metrics import roc_auc_score
R=Path(__file__).resolve().parents[2]
g=np.load(R/"cgdc_mob/results/G1_SOURCE_FROZEN.npz")
W,b=g["W"].astype(np.float64),g["b"].astype(np.float64); m,v=g["m"].T.astype(np.float64) if g["m"].shape[0]==768 else g["m"],None
m=g["m"].astype(np.float64); v=g["v"].astype(np.float64)
if m.shape[0]==768: m,v=m.T,v.T
mu_s=m.mean(0); var_s=v.mean(0)+m.var(0)
P=np.linalg.pinv(W)
P1=Path("E:/DOCO_PREPROCESSING/FULL_TABLE1_CLEAN/P1/places365/domains"); D=sorted(p.name for p in P1.iterdir())
DATA=[]
for d in D:
    z=np.load(P1/d/"samples.npz"); DATA.append((d[3:],(z["logits"].astype(np.float64)-b)@P.T,z["labels"],z["native_routing_mask"].astype(bool),z["batch_idx"]))
def negent(l):
    l=l-l.max(1,keepdims=True); p=np.exp(l); p/=p.sum(1,keepdims=True); return (p*np.log(p+1e-12)).sum(1)
def H(a,u): return 2*a*u/(a+u)
def run(sel="all",alpha=0.9,scale=False,lam=1.0):
    mt=None; vt=None; out=[]
    for name,F,y,nat,bi in DATA:
        pred=np.empty(len(y),int); ne=np.empty(len(y))
        for bb in np.unique(bi):
            i=bi==bb; f=F[i]
            if sel=="all": w=np.ones(len(f))
            elif sel=="nat": w=nat[i].astype(float)
            elif sel=="conf":  # label-free reliability: softmax max prob of current logits
                l=f@W.T+b; l=l-l.max(1,keepdims=True); p=np.exp(l); p/=p.sum(1,keepdims=True); w=p.max(1)
            if w.sum()<2: w=np.ones(len(f))
            w=w/w.sum(); bm=(w[:,None]*f).sum(0); bv=(w[:,None]*(f-bm)**2).sum(0)
            mt=bm if mt is None else alpha*mt+(1-alpha)*bm
            vt=bv if vt is None else alpha*vt+(1-alpha)*bv
            sc=np.sqrt(var_s/(vt+1e-6)) if scale else 1.0
            fp=f+lam*((mu_s+(f-mt)*sc)-f)
            l=fp@W.T+b; pred[i]=l.argmax(1); ne[i]=negent(l)
        k=y>=0; a=(pred[k]==y[k]).mean(); u=roc_auc_score(k,ne); out.append((a,u,H(a,u)))
    return np.array(out)
base=[]
for name,F,y,nat,bi in DATA:
    l=F@W.T+b; k=y>=0; a=(l.argmax(1)[k]==y[k]).mean(); u=roc_auc_score(k,negent(l)); base.append((a,u,H(a,u)))
base=np.array(base); print("A0      acc %.2f auc %.2f H %.2f"%tuple(100*base.mean(0)))
for cfg in [dict(sel="all"),dict(sel="nat"),dict(sel="conf"),dict(sel="all",alpha=0.5),dict(sel="all",alpha=0.98),
            dict(sel="all",scale=True),dict(sel="nat",scale=True),dict(sel="all",lam=0.5),dict(sel="conf",scale=True)]:
    r=run(**cfg); d=100*(r.mean(0)-base.mean(0))
    print(cfg, "acc %.2f auc %.2f H %.2f | d %+.2f %+.2f %+.2f | Hpos %d/15"%(*(100*r.mean(0)),*d,(r[:,2]>base[:,2]).sum()))
