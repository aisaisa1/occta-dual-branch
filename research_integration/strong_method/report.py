"""Per-domain and running-macro comparison of SM arms vs A0 (cached P1). CPU only."""
import json, sys, numpy as np
from pathlib import Path
from sklearn.metrics import roc_auc_score
P1=Path("E:/DOCO_PREPROCESSING/FULL_TABLE1_CLEAN/P1/places365/domains"); RUNS=Path("E:/DOCO_SM/runs/main/places365")
D=sorted(p.name for p in P1.iterdir())
def a0(d):
    m=json.loads((P1/d/"metrics.json").read_text()); return m
for arm in (sys.argv[1:] or ["PO","ML","PO_ML"]):
    rows=[]
    for d in D:
        f=RUNS/arm/d/"metrics.json"
        if not f.is_file(): break
        m=json.loads(f.read_text()); b=a0(d)
        if "acc" not in m: break
        bh=2*b["acc"]*b["auc"]/(b["acc"]+b["auc"])
        rows.append((d[3:],100*m["acc"],100*m["auc"],100*m["h"],100*(m["acc"]-b["acc"]),100*(m["auc"]-b["auc"]),100*(m["h"]-bh),100*m["fa_u"],100*m["fr_s"]))
    if not rows: continue
    print(f"== {arm} ({len(rows)}/15)   ACC   AUC    H  | dACC  dAUC   dH | FA_U FR_S")
    for r in rows: print(f"{r[0][:17]:17s} {r[1]:5.2f} {r[2]:5.2f} {r[3]:5.2f} | {r[4]:+5.2f} {r[5]:+5.2f} {r[6]:+5.2f} | {r[7]:4.1f} {r[8]:4.1f}")
    a=np.array([r[1:] for r in rows]).mean(0)
    print(f"{'MACRO':17s} {a[0]:5.2f} {a[1]:5.2f} {a[2]:5.2f} | {a[3]:+5.2f} {a[4]:+5.2f} {a[5]:+5.2f} | {a[6]:4.1f} {a[7]:4.1f}  Hpos {sum(r[6]>0 for r in rows)}/{len(rows)}")
