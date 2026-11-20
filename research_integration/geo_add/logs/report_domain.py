import json, sys
from pathlib import Path
import numpy as np
H = Path(r"c:\Users\s2\cl try\DOCO\research_integration\geo_add")
P1 = Path(r"E:\DOCO_PREPROCESSING\FULL_TABLE1_CLEAN\P1")
D = ["gaussian_noise","shot_noise","impulse_noise","defocus_blur","glass_blur","motion_blur","zoom_blur","snow","frost","fog","brightness","contrast","elastic_transform","pixelate","jpeg_compression"]
stream, arm, i = sys.argv[1], sys.argv[2], int(sys.argv[3])
m = json.loads((H/"runs/main"/stream/arm/f"{i:02d}_{D[i]}"/"metrics.json").read_text())
a = json.loads((P1/stream/"domains"/f"{i:02d}_{D[i]}"/"metrics.json").read_text())
dh=[];
for j in range(i+1):
    mj = json.loads((H/"runs/main"/stream/arm/f"{j:02d}_{D[j]}"/"metrics.json").read_text())
    aj = json.loads((P1/stream/"domains"/f"{j:02d}_{D[j]}"/"metrics.json").read_text())
    dh.append(100*(mj["h"]-aj["h"]))
f=lambda k: 100*(m[k]-a[k])
print(f"{stream} {arm} [{i+1}/15 {D[i]}] H {100*m['h']:.2f} vs DOCO+P1 {100*a['h']:.2f} (dH {f('h'):+.2f}) | ACC {100*m['acc']:.2f} (d {f('acc'):+.2f}) | AUROC {100*m['auc']:.2f} (d {f('auc'):+.2f}) | running mean dH {np.mean(dh):+.2f}, H>P1 in {sum(x>0 for x in dh)}/{len(dh)}", flush=True)
