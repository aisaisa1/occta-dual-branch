"""D20: control C1 (Bab 3) = average of K+1 independent DOCO paths (compute-matched to VRDD with K classification paths).
Prediction = mean softmax of DOCO seeds; score = best of {entropy of mean prob, energy of mean logit} (favourable to DOCO).
VRDD K1 (2x) vs C1 with 2 DOCO seeds; VRDD K3 (4x) vs C1 with 4 DOCO seeds. Places365 (DEV) or any stream with seeds 1-4."""
import sys, itertools, numpy as np
from pathlib import Path
from sklearn.metrics import roc_auc_score
def sm(l): l=l-l.max(1,keepdims=True); p=np.exp(l); return p/p.sum(1,keepdims=True)
def lse(l): m=l.max(1); return m+np.log(np.exp(l-m[:,None]).sum(1))
H=lambda a,u:2*a*u/(a+u)
R=Path("E:/DOCO_SM/runs"); RUN={1:"main",2:"seed2",3:"seed3",4:"seed4"}
lg=lambda p: np.load(p)["logits"].astype(np.float32)
st=sys.argv[1] if len(sys.argv)>1 else "places365"
P1=Path(f"E:/DOCO_PREPROCESSING/FULL_TABLE1_CLEAN/P1/{st}/domains"); D=sorted(p.name for p in P1.iterdir())
def doco(s,d): return np.load(P1/d/"samples.npz")["logits"].astype(np.float32) if s==1 else lg(R/RUN[s]/st/"A0"/d/"outputs.npz")
def ens(seeds):
    r=[]
    for d in D:
        y=np.load(P1/d/"samples.npz")["labels"]; k=y>=0
        Ls=[doco(s,d) for s in seeds]; P=sum(sm(L) for L in Ls)/len(Ls); Lm=sum(Ls)/len(Ls)
        a=(P.argmax(1)[k]==y[k]).mean(); ue=roc_auc_score(k,(P*np.log(P+1e-12)).sum(1)); un=roc_auc_score(k,lse(Lm))
        r.append([a,ue,un])
    r=100*np.array(r).mean(0); u=max(r[1],r[2]); return r[0],u,H(r[0],u)
for K,seeds in ((1,[(1,2),(2,3),(3,4),(1,3),(1,4),(2,4)]),(3,[(1,2,3,4)])):
    vals=np.array([ens(s) for s in seeds])
    print(f"C1 for K={K} ({K+1}x, {len(seeds)} combos): ACC {vals[:,0].mean():.2f} AUROC {vals[:,1].mean():.2f} H {vals[:,2].mean():.2f}"
          + (f" (sd over combos H {vals[:,2].std(ddof=1):.2f})" if len(seeds)>1 else ""))
