"""D0 CPU headroom diagnostic on Places365 (existing outputs only)."""
import json, numpy as np
from pathlib import Path
from sklearn.metrics import roc_auc_score
R=Path(__file__).resolve().parents[2]
P1=Path("E:/DOCO_PREPROCESSING/FULL_TABLE1_CLEAN/P1/places365/domains")
D=sorted(p.name for p in P1.iterdir())
def H(a,u): return 2*a*u/(a+u)
def ent(l):
    l=l-l.max(1,keepdims=True); p=np.exp(l); p/=p.sum(1,keepdims=True); return (p*np.log(p+1e-12)).sum(1)
def lse(l): m=l.max(1); return m+np.log(np.exp(l-m[:,None]).sum(1))
arms={"ADD":R/"geo_add/runs/main/places365/ADD","ALL":R/"known_recovery/runs/main/places365/ALL",
      "ADD_RAND":R/"geo_add/runs/main/places365/ADD_RAND","ADD_K":R/"known_recovery/runs/main/places365/ADD_K",
      "DROP":R/"geo_add/runs/main/places365/DROP"}
rows=[]
for d in D:
    z=np.load(P1/d/"samples.npz"); y=z["labels"]; k=y>=0; L=z["logits"]
    acc=(L.argmax(1)[k]==y[k]).mean()
    r={"dom":d[3:],"n_known":int(k.sum()),"A0_acc":acc}
    for nm,s in (("ent",ent(L)),("energy",lse(L)),("msp",np.exp(ent(L)*0)*np.exp(L.max(1)-lse(L))),("mls",L.max(1))):
        r["A0_auc_"+nm]=roc_auc_score(k,s)
    r["A0_H"]=H(acc,r["A0_auc_ent"])
    # pred-level oracle: top-5 acc (headroom of re-ranking)
    r["A0_top5"]=(np.argsort(-L[k],1)[:,:5]==y[k][:,None]).any(1).mean()
    for a,b in arms.items():
        f=b/d/"outputs.npz"
        if f.is_file():
            o=np.load(f); kk=o["labels"]>=0
            ac=(o["pred"][kk]==o["labels"][kk]).mean(); au=roc_auc_score(kk,o["negent"])
            r[a+"_acc"],r[a+"_auc"],r[a+"_H"]=ac,au,H(ac,au)
    rows.append(r)
import csv
keys=list(rows[0].keys()); keys+= [k for r in rows for k in r if k not in keys]
with open(Path(__file__).with_suffix(".csv"),"w",newline="") as f:
    w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(keys))); w.writeheader(); w.writerows(rows)
print(f"{'dom':18s} acc   aucE  aucEn aucMLS  H  | ADD_H ALL_H ALLacc ALLauc | top5")
for r in rows:
    print(f"{r['dom'][:18]:18s} {100*r['A0_acc']:.1f} {100*r['A0_auc_ent']:.1f} {100*r['A0_auc_energy']:.1f} {100*r['A0_auc_mls']:.1f} {100*r['A0_H']:.1f} | {100*r.get('ADD_H',0):.1f} {100*r.get('ALL_H',0):.1f} {100*r.get('ALL_acc',0):.1f} {100*r.get('ALL_auc',0):.1f} | {100*r['A0_top5']:.1f}")
m=lambda key:100*np.mean([r[key] for r in rows if key in r])
print("MACRO acc %.2f aucEnt %.2f aucEnergy %.2f aucMSP %.2f aucMLS %.2f H %.2f top5 %.2f"%(m('A0_acc'),m('A0_auc_ent'),m('A0_auc_energy'),m('A0_auc_msp'),m('A0_auc_mls'),m('A0_H'),m('A0_top5')))
for a in arms: print(a, "acc %.2f auc %.2f H %.2f"%(m(a+'_acc'),m(a+'_auc'),m(a+'_H')))
# per-domain oracle arm selection (upper bound of any domain-adaptive expansion policy among tested arms)
best=[max([r['A0_H']]+[r[a+'_H'] for a in arms if a+'_H' in r]) for r in rows]
print("oracle best-arm-per-domain H %.2f"%(100*np.mean(best)))
