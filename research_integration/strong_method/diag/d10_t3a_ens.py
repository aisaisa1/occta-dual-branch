"""D10: T3A (Iwasawa & Matsuo 2021) as the prediction head of the VRDD ensemble (CPU, exact features via pinv(W)).
Prediction only; detection score stays on the A0_ALL path, so T3A's calibration change cannot touch AUROC."""
import numpy as np, sys
from pathlib import Path
R=Path(__file__).resolve().parents[2]
g=np.load(R/"cgdc_mob/results/G1_SOURCE_FROZEN.npz"); W=g["W"].astype(np.float64); b=g["b"].astype(np.float64); Pinv=np.linalg.pinv(W)
Wn=W/np.linalg.norm(W,axis=1,keepdims=True)
P1=Path("E:/DOCO_PREPROCESSING/FULL_TABLE1_CLEAN/P1/places365/domains"); D=sorted(p.name for p in P1.iterdir()); RR=Path("E:/DOCO_SM/runs")
mem=sys.argv[1:] or ["A0","s2","s3"]
def lg(m,d):
    if m=="A0": return np.load(P1/d/"samples.npz")["logits"].astype(np.float64)
    p=RR/(f"seed{m[1:]}/places365/A0" if m[0]=="s" and m[1:].isdigit() else f"main/places365/{m}")/d/"outputs.npz"
    return np.load(p)["logits"].astype(np.float64)
def sm(l): l=l-l.max(1,keepdims=True); p=np.exp(l); return p/p.sum(1,keepdims=True)
for M in [int(x) for x in __import__("os").environ.get("T3A_M","200,500,100000").split(",")]:
    ST=[[] for _ in range(1000)]; accs=[]; base=[]
    for d in D:
        z=np.load(P1/d/"samples.npz"); y=z["labels"]; bi=z["batch_idx"]; k=y>=0
        Ls=[lg(m,d) for m in mem]; pe=sum(sm(l) for l in Ls)/len(Ls)
        Fm=sum((l-b)@Pinv.T for l in Ls)/len(Ls); Fn=Fm/np.linalg.norm(Fm,axis=1,keepdims=True)
        pred=np.empty(len(y),int)
        for bb in np.unique(bi):
            i=np.flatnonzero(bi==bb); pl=pe[i].argmax(1); en=-(pe[i]*np.log(pe[i]+1e-12)).sum(1)
            for j in range(len(i)): ST[pl[j]].append((en[j],Fn[i[j]]))
            C=np.empty_like(Wn)
            for c in range(1000):
                s=ST[c]
                if len(s)>M: s.sort(key=lambda t:t[0]); del s[M:]
                mc=(Wn[c]+sum(t[1] for t in s))/(1+len(s)); C[c]=mc/np.linalg.norm(mc)
            pred[i]=(Fn[i]@C.T).argmax(1)
        accs.append((pred[k]==y[k]).mean()); base.append((pe.argmax(1)[k]==y[k]).mean())
    print(f"M={M:3d} ensemble ACC {100*np.mean(base):.2f}  T3A-on-ensemble ACC {100*np.mean(accs):.2f} ({100*(np.mean(accs)-np.mean(base)):+.2f})")
