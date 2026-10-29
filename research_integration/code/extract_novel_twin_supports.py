"""Extract corrupted-twin novel supports for Experiment P1 (50 images).

The 50 corrupted twins of the clean novel supports (same base image identity,
filename-matched) are EXCLUDED from the novel test set by the Gate E manifest
rule, so using them as supports keeps support/test identities disjoint while
holding the base photos fixed (paired-domain design: only corruption state
differs between the clean and corruption-matched support variants).

Tiny GPU step (~50 forwards, seconds) -> cache/novel_twin_supports.npz
"""
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
from PIL import Image
from torchvision import transforms

REPO = Path(r"C:\Users\s2\cl try\DOCO\imagenet")
sys.path.insert(0, str(REPO))

from robustbench.model_zoo.enums import ThreatModel  # noqa: E402
from robustbench.utils import load_model  # noqa: E402
from method.vpt import PromptViT  # noqa: E402

RI = Path(r"C:\Users\s2\cl try\DOCO\research_integration")
NINCO_C_G5 = Path(r"D:\datasets\DOCO\NINCO_OOD_classes-C\gaussian_noise\5\images")


def main():
    out = RI / "cache/novel_twin_supports.npz"
    if out.exists():
        print("already exists:", out)
        return
    nc = json.load(open(RI / "manifests/novel_classes.json", encoding="utf-8"))
    items = []
    for i, cls in enumerate(nc["classes"]):
        for p in nc["supports"][cls]:
            items.append((str(NINCO_C_G5 / cls / os.path.basename(p)), i))
    assert len(items) == 50

    tf = transforms.Compose([transforms.CenterCrop(224), transforms.ToTensor()])
    base = load_model("Standard_VITB", "./ckpt", "imagenet", ThreatModel.corruptions)
    model = PromptViT(base, 8)
    model.prompts = torch.nn.Parameter(
        torch.from_numpy(np.load(RI / "cache/gateD_final_prompts.npy")))
    model = model.cuda().eval()

    raws, comps, paths, labels = [], [], [], []
    t0 = time.time()
    with torch.no_grad():
        for i in range(0, 50, 16):
            batch = items[i:i + 16]
            imgs = torch.stack([tf(Image.open(p).convert("RGB")) for p, _ in batch]).cuda()
            raws.append(model.forward_raw_features(imgs)[:, 0].float().cpu().numpy())
            comps.append(model.forward_features(imgs)[:, 0].float().cpu().numpy())
            paths += [p for p, _ in batch]
            labels += [l for _, l in batch]
    np.savez_compressed(out, raw_cls=np.concatenate(raws), comp_cls=np.concatenate(comps),
                        paths=np.asarray(paths), labels=np.asarray(labels))
    print(f"50 twin supports in {time.time() - t0:.1f}s -> {out}")


if __name__ == "__main__":
    main()
