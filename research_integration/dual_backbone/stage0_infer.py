"""Dual-backbone stage 0 (PROTOCOL_DB0.md): frozen, inference-only logits of candidate backbones on the OCTTA streams.

No adaptation and no labels in the model path. Same samples and order as the P1 sample lists (port_5080/p1_samples).
Images are opened through port_5080.linux_paths.to_linux (needs VRDD_DATA_ROOT). Each model uses its own eval transform.
Output: $DB0_OUT/<model>/<stream>/<NN_domain>.npz with logits (fp16), labels (eval only).

  python -B -m research_integration.dual_backbone.stage0_infer --streams places365 ssb_hard [--models ...]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

from research_integration.port_5080 import linux_paths as LP  # noqa: E402

OUT = Path(os.environ.get("DB0_OUT", "/media/aisya/Data/DOCO_5080/DB0"))
LISTS = REPO / "research_integration/port_5080/p1_samples"
CORR = ["gaussian_noise", "shot_noise", "impulse_noise", "defocus_blur", "glass_blur", "motion_blur", "zoom_blur", "snow",
        "frost", "fog", "brightness", "contrast", "elastic_transform", "pixelate", "jpeg_compression"]
MODELS = {  # name -> (kind, id)
    "vitb16_augreg2": ("timm", "vit_base_patch16_224.augreg2_in21k_ft_in1k"),   # VRDD/DOCO backbone, source-only reference
    "vitl16_augreg": ("timm", "vit_large_patch16_224.augreg_in21k_ft_in1k"),
    "vitl14_clip": ("timm", "vit_large_patch14_clip_224.openai_ft_in12k_in1k"),
    "convnextl_in22k": ("timm", "convnext_large.fb_in22k_ft_in1k"),
    "dinov2_b14_lc": ("hub", "dinov2_vitb14_lc"),
    "dinov2_l14_lc": ("hub", "dinov2_vitl14_lc"),
}


def build(kind, mid):
    if kind == "timm":
        import timm
        m = timm.create_model(mid, pretrained=True)
        tf = timm.data.create_transform(**timm.data.resolve_model_data_config(m), is_training=False)
    else:
        from torchvision import transforms as T
        m = torch.hub.load("facebookresearch/dinov2", mid, pretrained=True)
        tf = T.Compose([T.Resize(256, interpolation=T.InterpolationMode.BICUBIC), T.CenterCrop(224), T.ToTensor(),
                        T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])  # DINOv2 linear-eval transform
    return m.eval().cuda(), tf


class DS(torch.utils.data.Dataset):
    def __init__(self, paths, tf):
        self.paths, self.tf = paths, tf

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with Image.open(LP.to_linux(self.paths[i])) as im:
            return self.tf(im.convert("RGB"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--streams", nargs="+", default=["places365", "ssb_hard"])
    ap.add_argument("--models", nargs="+", default=list(MODELS))
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    meta = {}
    for name in a.models:
        kind, mid = MODELS[name]
        t0 = time.perf_counter()
        model, tf = build(kind, mid)
        n_params = sum(p.numel() for p in model.parameters())
        for st in a.streams:
            z = np.load(LISTS / f"{st}.npz", allow_pickle=False)
            od = OUT / name / st
            od.mkdir(parents=True, exist_ok=True)
            for i, c in enumerate(CORR):
                k = f"{i:02d}_{c}"
                f = od / f"{k}.npz"
                if f.is_file():
                    continue
                paths = z[f"{k}__paths"].tolist()
                dl = torch.utils.data.DataLoader(DS(paths, tf), batch_size=128, shuffle=False, num_workers=8)
                L = []
                with torch.no_grad():
                    for x in dl:
                        L.append(model(x.cuda(non_blocking=True)).float().cpu().numpy().astype(np.float16))
                np.savez(f, logits=np.concatenate(L), labels=z[f"{k}__labels"])
                print(f"{name} {st} {k} done {time.perf_counter() - t0:7.1f}s", flush=True)
        meta[name] = {"kind": kind, "id": mid, "params": n_params, "runtime_s": time.perf_counter() - t0}
        del model; torch.cuda.empty_cache()
    old = json.loads((OUT / "META.json").read_text()) if (OUT / "META.json").is_file() else {}
    old.update(meta)
    (OUT / "META.json").write_text(json.dumps(old, indent=1))


if __name__ == "__main__":
    main()
