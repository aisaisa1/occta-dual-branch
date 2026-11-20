"""D19: held-out 3-seed paired evaluation. VRDD-PO K1 seed s = PO_LR seed s (prediction) + PO_LR_ALL seed s (energy score);
K3 = mean softmax of PO_LR seeds 1-3 + PO_LR_ALL seed s. DOCO seed s: seed 1 = P1 cache, seeds 2,3 = A0 runs (entropy, official).
Metrics per domain, mean over 15 domains; paired deltas per seed; Wilcoxon over 15 domains x 3 seeds."""
import sys, json, numpy as np
from pathlib import Path
from sklearn.metrics import roc_auc_score
from scipy.stats import wilcoxon
def sm(l): l=l-l.max(1,keepdims=True); p=np.exp(l); return p/p.sum(1,keepdims=True)
def lse(l): m=l.max(1); return m+np.log(np.exp(l-m[:,None]).sum(1))
def ne(l): p=sm(l); return (p*np.log(p+1e-12)).sum(1)
H=lambda a,u:2*a*u/(a+u)
R=Path("E:/DOCO_SM/runs"); RUN={1:"main",2:"seed2",3:"seed3"}
lg=lambda p: np.load(p)["logits"].astype(np.float32)
out={}
for st in (sys.argv[1:] or ["textures","inaturalist","sun","ssb_hard","ninco"]):
    P1=Path(f"E:/DOCO_PREPROCESSING/FULL_TABLE1_CLEAN/P1/{st}/domains"); D=sorted(p.name for p in P1.iterdir())
    per={}  # seed -> list of rows per domain
    for s in (1,2,3):
        rows=[]
        for d in D:
            z=np.load(P1/d/"samples.npz"); y=z["labels"]; k=y>=0
            L0=z["logits"].astype(np.float32) if s==1 else lg(R/RUN[s]/st/"A0"/d/"outputs.npz")
            Lp=lg(R/RUN[s]/st/"PO_LR"/d/"outputs.npz"); La=lg(R/RUN[s]/st/"PO_LR_ALL"/d/"outputs.npz")
            P3=sum(sm(lg(R/RUN[j]/st/"PO_LR"/d/"outputs.npz")) for j in (1,2,3))/3
            a0=(L0.argmax(1)[k]==y[k]).mean(); u0=roc_auc_score(k,ne(L0)); u0e=roc_auc_score(k,lse(L0))
            a1=(Lp.argmax(1)[k]==y[k]).mean(); u1=roc_auc_score(k,lse(La)); a3=(P3.argmax(1)[k]==y[k]).mean()
            rows.append([a0,u0,H(a0,u0),u0e,H(a0,u0e),a1,u1,H(a1,u1),a3,H(a3,u1)])
        per[s]=100*np.array(rows)
    A=np.stack([per[s] for s in (1,2,3)])          # seed x domain x metric
    m=A.mean(1)                                      # seed x metric
    mu, sd = m.mean(0), m.std(0, ddof=1)
    dK1 = m[:,[5,6,7]]-m[:,[0,1,2]]; dK3 = m[:,[8,6,9]]-m[:,[0,1,2]]
    pH = wilcoxon((A[:,:,7]-A[:,:,2]).ravel()).pvalue; pA=wilcoxon((A[:,:,5]-A[:,:,0]).ravel()).pvalue; pU=wilcoxon((A[:,:,6]-A[:,:,1]).ravel()).pvalue
    out[st]={"DOCO":[mu[0],mu[1],mu[2]],"DOCO_sd":[sd[0],sd[1],sd[2]],"DOCO_energy":[mu[0],mu[3],mu[4]],
             "VRDD_K1":[mu[5],mu[6],mu[7]],"VRDD_K1_sd":[sd[5],sd[6],sd[7]],"VRDD_K3":[mu[8],mu[6],mu[9]],
             "dK1_per_seed":dK1.tolist(),"dK3_per_seed":dK3.tolist(),"p_wilcoxon_K1":{"acc":pA,"auc":pU,"h":pH},
             "H_pos_domains_K1":int(((A[:,:,7]-A[:,:,2])>0).sum())}
    o=out[st]
    print(f"{st:12s} DOCO {o['DOCO'][0]:.2f}/{o['DOCO'][1]:.2f}/{o['DOCO'][2]:.2f} | K1 {o['VRDD_K1'][0]:.2f}/{o['VRDD_K1'][1]:.2f}/{o['VRDD_K1'][2]:.2f} "
          f"d {o['VRDD_K1'][0]-o['DOCO'][0]:+.2f}/{o['VRDD_K1'][1]-o['DOCO'][1]:+.2f}/{o['VRDD_K1'][2]-o['DOCO'][2]:+.2f} | K3 H {o['VRDD_K3'][2]:.2f} "
          f"({o['VRDD_K3'][2]-o['DOCO'][2]:+.2f}) ACC {o['VRDD_K3'][0]:.2f} | dH/seed {np.round(dK1[:,2],2).tolist()} | H+ {o['H_pos_domains_K1']}/45 "
          f"| p acc {pA:.1e} auc {pU:.1e} h {pH:.1e}")
json.dump(out,open(Path(__file__).resolve().parents[1]/"logs"/"heldout_3seed.json","w"),indent=1,default=float)
