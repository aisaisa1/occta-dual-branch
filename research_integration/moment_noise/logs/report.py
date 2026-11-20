import json, sys
from pathlib import Path
import numpy as np
H=Path("E:/DOCO_MN/runs/main/places365"); P1=Path("E:/DOCO_PREPROCESSING/FULL_TABLE1_CLEAN/P1/places365/domains")
D=["gaussian_noise","shot_noise","impulse_noise","defocus_blur","glass_blur","motion_blur","zoom_blur","snow","frost","fog","brightness","contrast","elastic_transform","pixelate","jpeg_compression"]
arm,i=sys.argv[1],int(sys.argv[2])
L=lambda b,j: json.loads((b/f"{j:02d}_{D[j]}"/"metrics.json").read_text())
m,a=L(H/arm,i),L(P1,i)
dh=[100*(L(H/arm,j)["h"]-L(P1,j)["h"]) for j in range(i+1)]
s=f"{arm} [{i+1}/15 {D[i]}] H {100*m['h']:.2f} vs DOCO+P1 {100*a['h']:.2f} (dH {100*(m['h']-a['h']):+.2f}) | ACC d {100*(m['acc']-a['acc']):+.2f} | AUROC d {100*(m['auc']-a['auc']):+.2f} | running dH {np.mean(dh):+.2f}, H>P1 {sum(x>0 for x in dh)}/{len(dh)}"
a0=H/"A0"/f"{i:02d}_{D[i]}"/"metrics.json"
if a0.is_file() and arm!="A0":
    q=json.loads(a0.read_text()); s+=f" | same-state AUROC vs A0 {100*(m['auc_post_all']-q['auc_post_all']):+.2f}"
print(s, flush=True)
