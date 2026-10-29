"""Extract K-pool features (raw CLS and final-prompt compensated CLS) once.

Reads manifests/k_pool.csv; applies the identical eval transform used by the
DOCO stream (CenterCrop(224)+ToTensor, no external normalization - the
robustbench Standard_VITB consumes [0,1] inputs in this harness).

Outputs npz: raw_cls (N,768), comp_cls (N,768), labels (N,), paths.
"""
import argparse
import csv
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

REPO = Path(r"C:\Users\s2\cl try\DOCO\imagenet")
sys.path.insert(0, str(REPO))

from robustbench.model_zoo.enums import ThreatModel  # noqa: E402
from robustbench.utils import load_model  # noqa: E402
from method.vpt import PromptViT  # noqa: E402
from torchvision import transforms  # noqa: E402


class PathDataset(Dataset):
    def __init__(self, rows, transform):
        self.rows = rows
        self.transform = transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        img = Image.open(r["path"]).convert("RGB")
        return self.transform(img), int(r["label_int"]), i


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k_pool", required=True)
    ap.add_argument("--prompts", default=None,
                    help="final DOCO prompts npy for compensated features")
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch_size", type=int, default=64)
    args = ap.parse_args()

    rows = list(csv.DictReader(open(args.k_pool, encoding="utf-8")))
    wnids = sorted({r["label"] for r in rows})
    w2i = {w: i for i, w in enumerate(wnids)}
    for r in rows:
        r["label_int"] = w2i[r["label"]]
    tf = transforms.Compose([transforms.CenterCrop(224), transforms.ToTensor()])
    ds = PathDataset(rows, tf)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=4)

    base = load_model("Standard_VITB", "./ckpt", "imagenet", ThreatModel.corruptions)
    model = PromptViT(base, 8)
    if args.prompts is not None:
        with open(args.prompts, "rb") as f:
            p = np.load(f)
        model.prompts = torch.nn.Parameter(torch.from_numpy(p))
    model = model.cuda().eval()

    raws, comps, labels, paths = [], [], [], []
    t0 = time.time()
    with torch.no_grad():
        for img, lab, idx in loader:
            img = img.cuda()
            raw = model.forward_raw_features(img)[:, 0]
            comp = model.forward_features(img)[:, 0]
            raws.append(raw.float().cpu().numpy())
            comps.append(comp.float().cpu().numpy())
            labels.append(lab.numpy())
            for j in idx.numpy():
                paths.append(rows[int(j)]["path"])
    dt = time.time() - t0
    np.savez_compressed(
        args.out,
        raw_cls=np.concatenate(raws),
        comp_cls=np.concatenate(comps),
        labels=np.concatenate(labels),
        paths=np.asarray(paths),
    )
    print(f"done {len(paths)} samples in {dt:.1f}s -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
