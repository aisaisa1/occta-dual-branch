"""SE step 1: per-layer CLS features of the prompt-free model on ImageNet-train (source), for internal-classifier heads
(self-ensemble, Li et al., Neurocomputing 2025, adapted to ViT CLS tokens). Features follow PromptViT.layers_cls_features:
block-i output normalised by block-(i+1).norm1, last layer by vit.norm. Disjoint train/val splits drawn with a fixed seed;
images already used by src_stats (seed 20261116) are not excluded (irrelevant: no target data involved).
Output: E:/DOCO_SM/se/feats_{train,val}.npz  {X: [n,12,768] float16, y: [n]}

  python -B -m research_integration.strong_method.se_extract
"""
import json
import random
from pathlib import Path

from research_integration.geo_full_continual import run_geo as R  # installs the archived runtime first
from research_integration.hguc_e0 import update_e0 as e0  # HF offline cache before timm import

import numpy as np  # noqa: E402
import torch  # noqa: E402
import timm  # noqa: E402
from PIL import Image  # noqa: E402

OUT = Path("E:/DOCO_SM/se")
SEED = 20261118
N_TRAIN, N_VAL = 30, 10  # images per class
IMAGENET_TRAIN = Path(r"D:\datasets\DOCO\ImageNet\train")


def main():
    from research_integration.e0028_compat.stream_start import P1_DATA_DIR
    rt = R.rt
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / "feats_val.npz").exists():
        raise FileExistsError(OUT / "feats_val.npz")
    cfg, _ = rt.load_native_config("places365", "P1", OUT / "gpu_logs", rt.Path(P1_DATA_DIR), False)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    model = e0.doco.configure_model(e0.load_model(cfg.MODEL.ARCH, cfg.CKPT_DIR, cfg.CORRUPTION.DATASET,
                                                  e0.ThreatModel.corruptions).cuda(), cfg).eval()
    tf = timm.data.create_transform(**timm.data.resolve_model_data_config(model.vit), is_training=False)
    rng = random.Random(SEED)
    classes = sorted(p for p in IMAGENET_TRAIN.iterdir() if p.is_dir())
    split = {"train": [], "val": []}
    for ci, c in enumerate(classes):
        pick = rng.sample(sorted(c.iterdir()), N_TRAIN + N_VAL)
        split["train"] += [(f, ci) for f in pick[:N_TRAIN]]
        split["val"] += [(f, ci) for f in pick[N_TRAIN:]]
    info = {}
    with torch.no_grad():
        for name, items in split.items():
            X = np.empty((len(items), 12, 768), np.float16)
            y = np.array([c for _, c in items], np.int16)
            correct = 0
            for i in range(0, len(items), 64):
                x = torch.stack([tf(Image.open(f).convert("RGB")) for f, _ in items[i:i + 64]]).cuda()
                lay = model.layers_cls_features(x).view(x.shape[0], 12, -1)
                X[i:i + x.shape[0]] = lay.float().cpu().numpy().astype(np.float16)
                correct += int((model.vit.head(lay[:, -1]).argmax(1).cpu().numpy() == y[i:i + x.shape[0]]).sum())
            np.savez(OUT / f"feats_{name}.npz", X=X, y=y)
            info[name] = {"n": len(items), "final_head_top1": correct / len(items)}
            print(name, info[name], flush=True)
    (OUT / "extract_info.json").write_text(json.dumps(info, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
