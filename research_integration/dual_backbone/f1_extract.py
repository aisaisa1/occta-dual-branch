"""Stage F1 feature extraction (GPU, 5080; AUDIT_FEATURE_FUSION.md Amendment F1-A). Run only after approval.

Source: ImageNet train, classes sorted, files sorted per class; files[10:60] -> source_train (50 / class), files[60:70] ->
source_val (10 / class); files[0:10] are the D2 bank and are not used. ImageNet val is never read.
Dev: Places365 and SSB-Hard P1 sample lists (as E4); labels stored for evaluation only.
Per image: ViT-B/16 augreg2 (pinned safetensors) CLS after the final norm (768 d) and its head logits; DINOv2-L/14 `_lc`
head input (CLS of the last 4 blocks + mean patch of the last block, 5120 d).
Parity gates: ViT head(CLS) == model logits (max |d| <= 1e-3); DINO linear_head(input) == model logits (<= 1e-3); dev DINO
logits vs the DB0 cache (<= 0.05, as E4).
  python -B -m research_integration.dual_backbone.f1_extract --streams places365 ssb_hard
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
OUT = Path(os.environ.get("DB0_OUT", "/media/aisya/Data/DOCO_5080/DB0"))
F1 = OUT / "F1"
DATA = Path(os.environ.get("VRDD_DATA_ROOT", "/media/aisya/Data/Dual Branch/data"))
CKPT = REPO / ("reproduction_setup/.runtime/hf-cache/hub/models--timm--vit_base_patch16_224.augreg2_in21k_ft_in1k/"
               "snapshots/063c6c38a5d8510b2e57df480445e94b231dad2c/model.safetensors")
CKPT_SHA = "32aa17d6e17b43500f531d5f6dc9bc93e56ed8841b8a75682e1bb295d722405b"
CAND = "dinov2_l14_lc"
TRAIN, VAL = slice(10, 60), slice(60, 70)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def source_lists():
    root = DATA / "ImageNet" / "train"
    classes = sorted(d.name for d in root.iterdir() if d.is_dir())
    if len(classes) != 1000:
        raise SystemExit(f"expected 1000 classes in {root}")
    tr, va = [], []
    for ci, c in enumerate(classes):
        files = sorted(p.name for p in (root / c).iterdir() if p.suffix.lower() in (".jpeg", ".jpg", ".png"))
        if len(files) < 70:
            raise SystemExit(f"class {c} has {len(files)} images")
        tr += [(str(root / c / f), ci) for f in files[TRAIN]]
        va += [(str(root / c / f), ci) for f in files[VAL]]
    if set(p for p, _ in tr) & set(p for p, _ in va):
        raise SystemExit("source train / val overlap")
    return tr, va, classes


def main():
    import timm
    import torch
    from PIL import Image
    from safetensors.torch import load_file
    from torchvision import transforms as T
    from research_integration.dual_backbone.stage0_infer import CORR, LISTS
    from research_integration.port_5080 import linux_paths as LP

    ap = argparse.ArgumentParser()
    ap.add_argument("--streams", nargs="+", default=["places365", "ssb_hard"])
    a = ap.parse_args()
    if sha(CKPT) != CKPT_SHA:
        raise SystemExit("ViT checkpoint hash mismatch")
    torch.backends.cuda.matmul.allow_tf32 = False
    vit = timm.create_model("vit_base_patch16_224.augreg2_in21k_ft_in1k", pretrained=False)
    vit.load_state_dict(load_file(str(CKPT)))
    vit = vit.eval().cuda()
    from research_integration.dual_backbone.dcp import load_dinov2_lc_local as _ld
    dino = _ld().eval().cuda()   # local hub cache only, no download
    norm05 = T.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    tf_vit_dev = T.Compose([T.CenterCrop(224), T.ToTensor(), norm05])                       # P1 transform
    tf_vit_src = T.Compose([T.Resize(256, interpolation=T.InterpolationMode.BILINEAR), T.CenterCrop(224), T.ToTensor(), norm05])
    tf_dino = T.Compose([T.Resize(256, interpolation=T.InterpolationMode.BICUBIC), T.CenterCrop(224), T.ToTensor(),
                         T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])          # E4 / DB0

    class DS(torch.utils.data.Dataset):
        def __init__(self, paths, tfv, mapper):
            self.paths, self.tfv, self.mapper = paths, tfv, mapper

        def __len__(self):
            return len(self.paths)

        def __getitem__(self, i):
            with Image.open(self.mapper(self.paths[i])) as im:
                im = im.convert("RGB")
                return self.tfv(im), tf_dino(im)

    def dino_input(x):
        xs = dino.backbone.get_intermediate_layers(x, n=4, return_class_token=True)
        return torch.cat([xs[0][1], xs[1][1], xs[2][1], xs[3][1], xs[3][0].mean(dim=1)], dim=1)

    def run(paths, tfv, mapper):
        dl = torch.utils.data.DataLoader(DS(paths, tfv, mapper), batch_size=128, shuffle=False, num_workers=8)
        V, VL, D, DL = [], [], [], []
        with torch.no_grad():
            for xv, xd in dl:
                xv, xd = xv.cuda(non_blocking=True), xd.cuda(non_blocking=True)
                f = vit.forward_head(vit.forward_features(xv), pre_logits=True)
                lv = vit.head(f)
                if float((lv - vit(xv)).abs().max()) > 1e-3:
                    raise SystemExit("ViT head parity failed")
                di = dino_input(xd)
                ld = dino.linear_head(di)
                if float((ld - dino(xd)).abs().max()) > 1e-3:
                    raise SystemExit("DINO head parity failed")
                V.append(f.float().cpu().numpy().astype(np.float16)); VL.append(lv.float().cpu().numpy().astype(np.float16))
                D.append(di.float().cpu().numpy().astype(np.float16)); DL.append(ld.float().cpu().numpy().astype(np.float16))
        return [np.concatenate(z) for z in (V, VL, D, DL)]

    F1.mkdir(parents=True, exist_ok=True)
    meta = {"vit_ckpt_sha256": CKPT_SHA, "torch": torch.__version__}
    tr, va, classes = source_lists()
    for name, lst in (("source_train", tr), ("source_val", va)):
        f = F1 / f"{name}.npz"
        if f.is_file():
            continue
        t0 = time.perf_counter()
        V, VL, D, DL = run([p for p, _ in lst], tf_vit_src, lambda p: p)
        paths = "\n".join(p for p, _ in lst)
        np.savez(f, vit=V, dino=D, labels=np.array([y for _, y in lst]), paths_sha256=hashlib.sha256(paths.encode()).hexdigest())
        meta[name] = {"n": len(lst), "seconds": time.perf_counter() - t0}
        print(name, len(lst), flush=True)
    for st in a.streams:
        z = np.load(LISTS / f"{st}.npz", allow_pickle=False)
        (F1 / st).mkdir(exist_ok=True)
        for i, c in enumerate(CORR):
            k = f"{i:02d}_{c}"
            f = F1 / st / f"{k}.npz"
            if f.is_file():
                continue
            t0 = time.perf_counter()
            V, VL, D, DL = run(z[f"{k}__paths"].tolist(), tf_vit_dev, LP.to_linux)
            ref = np.load(OUT / CAND / st / f"{k}.npz")["logits"]
            dmax = float(np.abs(DL.astype(np.float32) - ref.astype(np.float32)).max())
            if dmax > 0.05:
                raise SystemExit(f"DINO logits differ from DB0 cache on {st} {k}: {dmax}")
            np.savez(f, vit=V, vit_logits=VL, dino=D, labels=z[f"{k}__labels"])
            meta[f"{st}/{k}"] = {"seconds": time.perf_counter() - t0, "dino_logit_max_abs_diff_vs_db0": dmax}
            print(st, k, f"{time.perf_counter() - t0:.0f}s", flush=True)
    old = json.loads((F1 / "META.json").read_text()) if (F1 / "META.json").is_file() else {}
    old.update(meta)
    (F1 / "META.json").write_text(json.dumps(old, indent=1))


if __name__ == "__main__":
    main()
