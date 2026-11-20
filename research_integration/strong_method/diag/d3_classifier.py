"""D3: ACC headroom of class-level classifier refinement on cached A0 features (CPU). Labels: metrics + ORACLE rows only."""
import numpy as np
from pathlib import Path
from sklearn.metrics import roc_auc_score
exec(open(Path(__file__).with_name("d2_feature_shift.py")).read().split("base=[]")[0])
def soft(l):
    l=l-l.max(1,keepdims=True); p=np.exp(l); return p/p.sum(1,keepdims=True)
Wn=W/np.linalg.norm(W,axis=1,keepdims=True)
def evaluate(fn):
    out=[]
    for name,F,y,nat,bi in DATA:
        L=fn(name,F,y,nat,bi); k=y>=0; a=(L.argmax(1)[k]==y[k]).mean(); u=roc_auc_score(k,negent(L)); out.append((a,u,H(a,u)))
    return np.array(out)
base=evaluate(lambda n,F,y,nat,bi:F@W.T+b)
def rep(tag,r): d=100*(r.mean(0)-base.mean(0)); print(f"{tag:34s} acc %.2f auc %.2f H %.2f | d %+.2f %+.2f %+.2f"%(*(100*r.mean(0)),*d))
rep("A0",base)
# ORACLE: per-domain target class means of KNOWN samples with true labels (upper bound of prototype refinement, leaky)
def oracle_ncm(n,F,y,nat,bi):
    k=y>=0; Fn=F/np.linalg.norm(F,axis=1,keepdims=True); C=Wn.copy()
    for c in np.unique(y[k]):
        mc=Fn[y==c].mean(0); C[c]=mc/np.linalg.norm(mc)
    return 30*(Fn@C.T)
rep("ORACLE target-class-mean NCM",evaluate(oracle_ncm))
# T3A (Iwasawa&Matsuo 2021): support = head weights + pseudo-labelled target features, filter by entropy (keep M lowest per class), cosine centroids
def t3a(M=20,temp=30):
    def fn(n,F,y,nat,bi):
        if not hasattr(t3a,"S"): pass
        L=np.empty((len(F),1000))
        for bb in np.unique(bi):
            i=np.flatnonzero(bi==bb); f=F[i]; fn_=f/np.linalg.norm(f,axis=1,keepdims=True)
            lo=f@W.T+b; p=soft(lo); pl=p.argmax(1); en=-(p*np.log(p+1e-12)).sum(1)
            for j in range(len(i)): ST[pl[j]].append((en[j],fn_[j]))
            C=np.empty_like(Wn)
            for c in range(1000):
                s=ST[c]
                if len(s)>M: s.sort(key=lambda t:t[0]); del s[M:]
                vecs=[Wn[c]]+[t[1] for t in s]; mc=np.mean(vecs,0); C[c]=mc/np.linalg.norm(mc)
            L[i]=temp*(fn_@C.T)
        return L
    return fn
for M in (5,20,50):
    ST=[[] for _ in range(1000)]; rep(f"T3A M={M} (continual, no reset)",evaluate(t3a(M)))
