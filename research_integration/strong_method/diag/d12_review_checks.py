"""D12: checks requested by the external review (exact CPU). Baseline = mean of DOCO+P1 seeds 1-3 (entropy, official).
(1) fair same-baseline table; (2) ablation pred=A0 single, score=A0_ALL; (3) direct variance-reduction test:
per-sample member disagreement vs error, and ensemble gain decomposition (Krogh-Vedelsby style on probabilities)."""
import numpy as np
from pathlib import Path
from sklearn.metrics import roc_auc_score
P1=Path("E:/DOCO_PREPROCESSING/FULL_TABLE1_CLEAN/P1/places365/domains"); D=sorted(p.name for p in P1.iterdir()); R=Path("E:/DOCO_SM/runs")
def sm(l): l=l-l.max(1,keepdims=True); p=np.exp(l); return p/p.sum(1,keepdims=True)
def lse(l): m=l.max(1); return m+np.log(np.exp(l-m[:,None]).sum(1))
def ne(l): p=sm(l); return (p*np.log(p+1e-12)).sum(1)
H=lambda a,u:2*a*u/(a+u)
acc={}; dis=[]; gain_by_dis=[]
for d in D:
    z=np.load(P1/d/"samples.npz"); y=z["labels"]; k=y>=0
    S=[z["logits"].astype(np.float32)]+[np.load(R/f"seed{j}/places365/A0"/d/"outputs.npz")["logits"].astype(np.float32) for j in (2,3)]
    la=np.load(R/"main/places365/A0_ALL"/d/"outputs.npz")["logits"].astype(np.float32)
    P=[sm(l) for l in S]; pe=sum(P)/3
    def rec(name,pred,score): a=(pred[k]==y[k]).mean(); u=roc_auc_score(k,score); acc.setdefault(name,[]).append((a,u,H(a,u)))
    for j,l in enumerate(S): rec(f"DOCO seed{j+1} (entropy)",l.argmax(1),ne(l))
    rec("DOCO 3-seed ensemble, entropy of mean",pe.argmax(1),(pe*np.log(pe+1e-12)).sum(1))
    rec("DOCO 3-seed ensemble, energy of mean logit",pe.argmax(1),lse(sum(S)/3))
    for j,l in enumerate(S): rec(f"ablation pred=seed{j+1}, score=A0_ALL energy",l.argmax(1),lse(la))
    rec("VRDD (3-seed pred + A0_ALL energy)",pe.argmax(1),lse(la))
    # variance test on knowns: disagreement = fraction of members whose argmax differs from the ensemble argmax
    pr=np.stack([p.argmax(1) for p in P]); ens=pe.argmax(1)
    dg=(pr!=ens[None]).mean(0)[k]; e_single=np.mean([(pr[j][k]!=y[k]) for j in range(3)],0); e_ens=(ens[k]!=y[k]).astype(float)
    for lvl in (0,1/3,2/3):
        m=np.isclose(dg,lvl)
        if m.any(): gain_by_dis.append((lvl,m.mean(),(e_single[m]-e_ens[m]).mean(),e_single[m].mean()))
    # ambiguity decomposition of squared prob error: mean member loss - ensemble loss = mean member diversity
    Y=np.zeros_like(pe); Y[np.arange(len(y))[k],y[k]]=1
    ml=np.mean([((P[j][k]-Y[k])**2).sum(1).mean() for j in range(3)]); el=((pe[k]-Y[k])**2).sum(1).mean()
    dv=np.mean([((P[j][k]-pe[k])**2).sum(1).mean() for j in range(3)]); dis.append((ml,el,dv))
b=np.array([np.array(acc[f"DOCO seed{j} (entropy)"]).mean(0) for j in (1,2,3)])
bm,bs=100*b.mean(0),100*b.std(0,ddof=1)
print(f"BASELINE DOCO+P1 3 seeds: ACC {bm[0]:.2f}±{bs[0]:.2f} AUC {bm[1]:.2f}±{bs[1]:.2f} H {bm[2]:.2f}±{bs[2]:.2f}")
for name,v in acc.items():
    m=100*np.array(v).mean(0); print(f"{name:46s} ACC {m[0]:.2f} ({m[0]-bm[0]:+.2f}) AUC {m[1]:.2f} ({m[1]-bm[1]:+.2f}) H {m[2]:.2f} ({m[2]-bm[2]:+.2f})")
g=np.array(gain_by_dis)
for lvl in (0,1/3,2/3):
    r=g[np.isclose(g[:,0],lvl)]
    print(f"disagreement {lvl:.2f}: share {100*r[:,1].mean():.1f}% | mean single-member err {100*r[:,3].mean():.1f}% | ensemble error reduction {100*r[:,2].mean():+.2f} pp")
dd=np.array(dis).mean(0); print(f"ambiguity decomposition (Brier on knowns): mean member {dd[0]:.4f} = ensemble {dd[1]:.4f} + diversity {dd[2]:.4f} (check {dd[1]+dd[2]:.4f})")
