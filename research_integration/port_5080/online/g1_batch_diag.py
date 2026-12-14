"""PART 11 A2 source check for G1 (GPU, inference only): is the DINOv2 online-vs-cache difference caused by the batch size
alone? Textures domain 00, first 256 samples of the P1 list, DINOv2-L lc loaded and fed exactly as dino_list_infer.py
(local hub, dino_transform, TF32 off), forwarded at batch 128 and at batch 64, with and without
torch.use_deterministic_algorithms(True) (the harness process sets it). Each result is compared with the cache (fp16).
"""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

from research_integration.port_5080 import linux_paths as LP  # noqa: E402
from research_integration.shared_trunk import prompt_dino as PD  # noqa: E402
from research_integration.shared_trunk.run_st import dino_transform  # noqa: E402

k = "00_gaussian_noise"
z = np.load(REPO / "research_integration/port_5080/p1_samples/textures.npz")
paths = z[f"{k}__paths"].tolist()[:256]
cache = np.load(Path(os.environ["DB0_OUT"]) / "dinov2_l14_lc/textures" / f"{k}.npz")["logits"][:256]
tf = dino_transform()
x = []
for p in paths:
    with Image.open(LP.to_linux(p)) as im:
        x.append(tf(im.convert("RGB")))
x = torch.stack(x)
torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
m = PD.load_dinov2_lc_local().cuda().eval()
out = {}
for det in (False, True):
    torch.use_deterministic_algorithms(det)
    for bs in (128, 64):
        with torch.no_grad():
            L = np.concatenate([m(x[i:i + bs].cuda()).float().cpu().numpy() for i in range(0, 256, bs)])
        L16 = L.astype(np.float16)
        out[f"det={det}|batch={bs}"] = {"fp16_bitwise_equal_cache": bool(np.array_equal(L16, cache)),
                                        "fp16_diff_elems": int((L16 != cache).sum()),
                                        "max_abs_fp32_vs_cache": float(np.abs(L - cache.astype(np.float32)).max())}
        out[f"det={det}|batch={bs}"]["_L"] = L
r = {kk: {a: b for a, b in v.items() if a != "_L"} for kk, v in out.items()}
r["b64_vs_b128_same_flags_max_abs_fp32"] = float(np.abs(out["det=True|batch=64"]["_L"] - out["det=True|batch=128"]["_L"]).max())
r["det_on_vs_off_b128_max_abs_fp32"] = float(np.abs(out["det=True|batch=128"]["_L"] - out["det=False|batch=128"]["_L"]).max())
print(json.dumps(r, indent=1))
dst = REPO / "research_integration/port_5080/PACE_FINAL/13_online/g1_batch_diag.json"
dst.write_text(json.dumps(r, indent=1))
