"""DINOv2-L/14 + linear head logits on the 3060 for every P1-cache domain (FREEZE_DB1_SYSTEM.md). Frozen, no labels in the model.
Same images and order as the P1 cache `paths`; DB0 transform; batch 128; logits float16; resume-safe (finished domains kept).
Per domain: runtime_s and peak reserved GPU memory in a sidecar json.
  set TORCH_HOME=reproduction_setup/.runtime/torch-cache
  python -B -m research_integration.dual_backbone.dino_infer_3060 [--smoke]
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision import transforms as T

SETS = {"imagenet_c": "E:/DOCO_PREPROCESSING/FULL_TABLE1_CLEAN/P1", "laion_c": "E:/DOCO_PREPROCESSING/LAION_P1/P1"}
OUT = Path(os.environ.get("DINO3060_OUT", "E:/DOCO_DB_3060/dinov2_l14_lc"))
ST = ["places365", "ssb_hard", "textures", "inaturalist", "sun", "ninco"]   # dev first, then test
TF = T.Compose([T.Resize(256, interpolation=T.InterpolationMode.BICUBIC), T.CenterCrop(224), T.ToTensor(),
                T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])


class DS(torch.utils.data.Dataset):
    def __init__(self, paths):
        self.paths = paths

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with Image.open(self.paths[i]) as im:
            return TF(im.convert("RGB"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="ImageNet-C places365 domain 0 only")
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    from research_integration.dual_backbone.dcp import load_dinov2_lc_local
    model = load_dinov2_lc_local().eval().cuda()
    n_params = sum(p.numel() for p in model.parameters())
    for sname, root in SETS.items():
        for st in ST:
            for d in sorted(glob.glob(f"{root}/{st}/domains/*")):
                k = Path(d).name
                f = OUT / sname / st / f"{k}.npz"
                if f.is_file():
                    continue
                f.parent.mkdir(parents=True, exist_ok=True)
                z = np.load(f"{d}/samples.npz", allow_pickle=True)
                paths = [str(p) for p in z["paths"]]
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize(); t0 = time.perf_counter()
                dl = torch.utils.data.DataLoader(DS(paths), batch_size=128, shuffle=False, num_workers=6)
                L = []
                with torch.no_grad():
                    for x in dl:
                        L.append(model(x.cuda(non_blocking=True)).float().cpu().numpy().astype(np.float16))
                torch.cuda.synchronize(); rt = time.perf_counter() - t0
                L = np.concatenate(L)
                assert len(L) == len(paths)
                tmp = f.with_suffix(".tmp.npz")
                np.savez(tmp, logits=L, labels=z["labels"])
                os.replace(tmp, f)
                y = z["labels"]; kn = y >= 0
                meta = {"runtime_s": rt, "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30, "n": len(paths),
                        "acc_known": float((L.argmax(1)[kn] == y[kn]).mean()), "params": n_params,
                        "paths_sha256": hashlib.sha256("\n".join(paths).encode()).hexdigest(),
                        "device": torch.cuda.get_device_name(0)}
                f.with_suffix(".json").write_text(json.dumps(meta, indent=1))
                print(f"{sname} {st} {k} {rt:6.1f}s acc {100 * meta['acc_known']:.2f}", flush=True)
                if a.smoke:
                    return


if __name__ == "__main__":
    main()
