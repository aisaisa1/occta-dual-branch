r"""(1) energy_schematic.svg/png: ILLUSTRATIVE known/unknown energy densities for the overview figure (not data).
(2) energy_doco_vs_vrdd.png/pdf: REAL energy densities, Places365 seed 1, per-domain standardised, DOCO vs VRDD detection path."""
import numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.stats import gaussian_kde, norm
from scipy.special import logsumexp
from sklearn.metrics import roc_auc_score
plt.rcParams["font.family"]="DejaVu Sans"
RD,GN="#E0201B","#2E9B57"
def style(ax,xlab="s(x)"):
    ax.set_yticks([]); ax.set_xticks([]); [ax.spines[p].set_visible(False) for p in ("top","right","left")]
    ax.annotate("",xy=(1.0,0),xytext=(0,0),xycoords="axes fraction",arrowprops=dict(arrowstyle="-|>",lw=1,color="#333333"))
    ax.text(1.0,-0.06,xlab,transform=ax.transAxes,ha="right",va="top",fontsize=8)
def dens(ax,x,yu,yk,lab=True):
    for y,col,l in ((yu,RD,"unknown"),(yk,GN,"known")):
        ax.fill_between(x,y,color=col,alpha=0.35,lw=0); ax.plot(x,y,color=col,lw=1.6)
        if lab: i=y.argmax(); ax.text(x[i],y[i]*1.05,l,color=col,ha="center",va="bottom",fontsize=8,fontweight="bold")
    ax.set_ylim(0,max(yu.max(),yk.max())*1.3)
# (1) schematic
x=np.linspace(-4,6,500); fig,ax=plt.subplots(figsize=(3.0,0.95),dpi=100)
dens(ax,x,norm.pdf(x,-0.6,0.9),norm.pdf(x,2.6,1.1)); style(ax)
fig.patch.set_alpha(0); ax.patch.set_alpha(0); fig.tight_layout(pad=0.15)
fig.savefig("energy_schematic.svg",transparent=True); fig.savefig("energy_schematic.png",dpi=300,transparent=True); plt.close(fig)
# (2) real comparison
P1=Path("E:/DOCO_PREPROCESSING/FULL_TABLE1_CLEAN/P1/places365/domains"); D=sorted(p.name for p in P1.iterdir())
src={"DOCO":lambda d:P1/d/"samples.npz","VRDD (jalur deteksi)":lambda d:Path("E:/DOCO_SM/runs/main/places365/PO_LR_ALL")/d/"outputs.npz"}
fig,axs=plt.subplots(1,2,figsize=(6.6,1.9),dpi=100,sharex=True)
for ax,(name,fn) in zip(axs,src.items()):
    Z,K,au=[],[],[]
    for d in D:
        z=np.load(fn(d)); s=logsumexp(z["logits"].astype(np.float32),1); k=z["labels"]>=0
        au.append(roc_auc_score(k,s)); Z.append((s-s.mean())/s.std()); K.append(k)
    z=np.concatenate(Z); k=np.concatenate(K); xx=np.linspace(-3.5,3.0,500)
    dens(ax,xx,gaussian_kde(z[~k])(xx),gaussian_kde(z[k])(xx)); style(ax,"energi s(x), distandardisasi per domain")
    ax.set_title(f"{name}\nAUROC {100*np.mean(au):.1f} (rata-rata 15 domain)",fontsize=9)
    print(name, round(100*np.mean(au),2))
fig.tight_layout(pad=0.4); fig.savefig("energy_doco_vs_vrdd.png",dpi=300,bbox_inches="tight"); fig.savefig("energy_doco_vs_vrdd.pdf",bbox_inches="tight")
