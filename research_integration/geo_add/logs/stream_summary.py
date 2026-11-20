import json, sys
from pathlib import Path
import numpy as np
s=sys.argv[1]
D=["gaussian_noise","shot_noise","impulse_noise","defocus_blur","glass_blur","motion_blur","zoom_blur","snow","frost","fog","brightness","contrast","elastic_transform","pixelate","jpeg_compression"]
R=Path(r"c:/Users/s2/cl try/DOCO/research_integration")
P1=Path("E:/DOCO_PREPROCESSING/FULL_TABLE1_CLEAN/P1")/s/"domains"
A=R/"geo_add/runs/main"/s/"ADD"; G=R/"geo_full_table1/runs/main"/s/"GEO"
L=lambda b,j: json.loads((b/f"{j:02d}_{D[j]}"/"metrics.json").read_text())
a=[L(P1,j) for j in range(15)]; ad=[L(A,j) for j in range(15)]; g=[L(G,j) for j in range(15)]
m=lambda X,k: 100*np.mean([x[k] for x in X])
print(f"STREAM {s} DONE | DOCO+P1 ACC {m(a,'acc'):.2f} AUROC {m(a,'auc'):.2f} H {m(a,'h'):.2f} | ADD ACC {m(ad,'acc'):.2f} AUROC {m(ad,'auc'):.2f} H {m(ad,'h'):.2f} FA_U {m(ad,'fa_u'):.1f} FR_S {m(ad,'fr_s'):.1f} | dH {m(ad,'h')-m(a,'h'):+.2f} (H>P1 {sum(x['h']>y['h'] for x,y in zip(ad,a))}/15) | GEO_K dH {m(g,'h')-m(a,'h'):+.2f}", flush=True)
