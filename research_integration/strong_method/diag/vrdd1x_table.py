import glob, json, numpy as np, sys
from sklearn.metrics import roc_auc_score
R="E:/DOCO_SM/runs"
def logsm(l): l=l.astype(np.float64); l=l-l.max(1,keepdims=True); return l-np.log(np.exp(l).sum(1,keepdims=True))
def lse(l): l=l.astype(np.float64); m=l.max(1); return m+np.log(np.exp(l-m[:,None]).sum(1))
def negent(l): lp=logsm(l); return (np.exp(lp)*lp).sum(1)
H=lambda a,u: 2*a*u/(a+u)
def doms(p): return [d.replace("\\","/").split("/")[-1] for d in sorted(glob.glob(p+"/*")) if not d.endswith(".json")]
def evalset(p1root, tags, streams, nd):
    out={}
    for st in streams:
        per_seed=[]
        for si,tag in enumerate(tags):
            rows=[]
            ds=doms(f"{p1root}/{st}/domains")
            for k in ds[:nd]:
                if si==0:
                    z=np.load(f"{p1root}/{st}/domains/{k}/samples.npz"); L0,y=z["logits"],z["labels"]
                else:
                    f=f"{R}/{tag}/{st}/A0/{k}/outputs.npz"
                    try: z=np.load(f)
                    except FileNotFoundError: rows=None; break
                    L0,y=z["logits"],z["labels"]
                tg = tags[0] if si==0 else tag
                try:
                    o1=np.load(f"{R}/{tags[si] if si>0 else MAIN}/{st}/PO_LR/{k}/outputs.npz")
                except FileNotFoundError: rows=None; break
                L1=o1["logits"]; assert (o1["labels"]==y).all()
                try: L2=np.load(f"{R}/{tags[si] if si>0 else MAIN}/{st}/PO_LR_ALL/{k}/outputs.npz")["logits"]
                except FileNotFoundError: L2=None
                kn=y>=0
                a0=(L0.argmax(1)[kn]==y[kn]).mean(); a1=(L1.argmax(1)[kn]==y[kn]).mean()
                u0e=roc_auc_score(kn,negent(L0)); u0E=roc_auc_score(kn,lse(L0)); u1E=roc_auc_score(kn,lse(L1))
                r=[a0,u0e,H(a0,u0e),u0E,H(a0,u0E),a1,u1E,H(a1,u1E)]
                if L2 is not None: u2=roc_auc_score(kn,lse(L2)); r+= [u2,H(a1,u2)]
                else: r+=[np.nan,np.nan]
                rows.append(r)
            if rows: per_seed.append(100*np.array(rows))
        out[st]=per_seed
    return out
def report(name,out):
    print(f"\n### {name}")
    print("stream        seeds | DOCO ACC AUROCent  Hent | DOCO AUROCen Hen | VRDD-1x ACC AUROC   H  | dACC  dAUROC  dH (vs DOCO-ent) dH(vs DOCO-en) | ACC win  H win | VRDD-2x AUROC H")
    allm=[]
    for st,ps in out.items():
        if not ps: continue
        m=np.mean([p.mean(0) for p in ps],0); allm.append(m)
        cat=np.concatenate(ps)
        wa=int((cat[:,5]>cat[:,0]).sum()); wh=int((cat[:,7]>cat[:,2]).sum())
        print(f"{st:12s}  {len(ps)}    | {m[0]:6.2f} {m[1]:7.2f} {m[2]:6.2f} | {m[3]:7.2f} {m[4]:6.2f} | {m[5]:6.2f} {m[6]:6.2f} {m[7]:6.2f} | {m[5]-m[0]:+5.2f} {m[6]-m[1]:+6.2f} {m[7]-m[2]:+6.2f}        {m[7]-m[4]:+6.2f}      | {wa:3d}/{len(cat)} {wh:3d}/{len(cat)} | {m[8]:6.2f} {m[9]:6.2f}")
    m=np.mean(allm,0)
    print(f"{'MEAN':12s}       | {m[0]:6.2f} {m[1]:7.2f} {m[2]:6.2f} | {m[3]:7.2f} {m[4]:6.2f} | {m[5]:6.2f} {m[6]:6.2f} {m[7]:6.2f} | {m[5]-m[0]:+5.2f} {m[6]-m[1]:+6.2f} {m[7]-m[2]:+6.2f}        {m[7]-m[4]:+6.2f}      |               | {m[8]:6.2f} {m[9]:6.2f}")
ST=["places365","textures","inaturalist","sun","ssb_hard","ninco"]
MAIN="main"; report("ImageNet-C, seeds 1-3 (3060)", evalset("E:/DOCO_PREPROCESSING/FULL_TABLE1_CLEAN/P1",["main","seed2","seed3"],ST,15))
MAIN="L_main"; report("LAION-C, seed 1 (+ seeds 2-3 where complete) (3060)", evalset("E:/DOCO_PREPROCESSING/LAION_P1/P1",["L_main","seed2_laion","seed3_laion"],ST,6))
