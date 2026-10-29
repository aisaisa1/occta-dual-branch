"""P2 panel feature extraction: novel test under a SECOND corruption.

Identical to extract_panel_b_features.py except the novel-test root
(NINCO_OOD_classes-C/<corruption>/5/images instead of gaussian_noise).
Clean novel supports (5-shot), old supports (5-shot), manifests, labels,
model, prompts, and eval transform are byte-identical to the original run;
only the corruption of the held-out novel test images differs.

Output: cache/p2_panel_features.npz (same schema as panelB_features.npz).
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

REPO = Path(r"C:\Users\s2\cl try\DOCO\imagenet")
sys.path.insert(0, str(REPO))

from robustbench.model_zoo.enums import ThreatModel  # noqa: E402
from robustbench.utils import load_model  # noqa: E402
from method.vpt import PromptViT  # noqa: E402

NINCO_C_ROOT = Path(r"D:\datasets\DOCO\NINCO_OOD_classes-C")


def build_items(manifests, ninco_c_root):
    nc = json.load(open(manifests / "novel_classes.json", encoding="utf-8"))
    oc = json.load(open(manifests / "old_classes.json", encoding="utf-8"))
    items = []
    for i, cls in enumerate(nc["classes"]):
        for p in nc["supports"][cls]:
            items.append((p, i, "novel_support"))
        sup_names = {os.path.basename(p) for p in nc["supports"][cls]}
        test_dir = ninco_c_root / cls
        for fn in sorted(os.listdir(test_dir)):
            if fn not in sup_names:
                items.append((str(test_dir / fn), i, "novel_test"))
    for j, wnid in enumerate(oc["classes"]):
        for p in oc["supports"][wnid]:
            items.append((p, j, "old_support"))
    return items, nc, oc


class ItemDataset(Dataset):
    def __init__(self, items, transform):
        self.items = items
        self.transform = transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, label, _ = self.items[i]
        img = Image.open(path).convert("RGB")
        return self.transform(img), label, i


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corruption", default="brightness")
    ap.add_argument("--severity", default="5")
    ap.add_argument("--manifests",
                    default=r"C:\Users\s2\cl try\DOCO\research_integration\manifests")
    ap.add_argument("--prompts",
                    default=r"C:\Users\s2\cl try\DOCO\research_integration\cache\gateD_final_prompts.npy")
    ap.add_argument("--out",
                    default=r"C:\Users\s2\cl try\DOCO\research_integration\cache\p2_panel_features.npz")
    ap.add_argument("--batch_size", type=int, default=64)
    args = ap.parse_args()

    root = NINCO_C_ROOT / args.corruption / args.severity / "images"
    items, nc, oc = build_items(Path(args.manifests), root)
    groups = np.array([g for _, _, g in items])
    labels = np.array([l for _, l, _ in items])
    paths = [p for p, _, _ in items]
    counts = {g: int((groups == g).sum()) for g in sorted(set(groups))}
    print("item counts:", counts, flush=True)
    assert counts["novel_support"] == 50 and counts["old_support"] == 500
    assert counts["novel_test"] == 885, counts

    tf = transforms.Compose([transforms.CenterCrop(224), transforms.ToTensor()])
    ds = ItemDataset(items, tf)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=4)

    base = load_model("Standard_VITB", "./ckpt", "imagenet", ThreatModel.corruptions)
    model = PromptViT(base, 8)
    with open(args.prompts, "rb") as f:
        p = np.load(f)
    model.prompts = torch.nn.Parameter(torch.from_numpy(p))
    model = model.cuda().eval()

    raws, comps = [], []
    t0 = time.time()
    with torch.no_grad():
        for img, lab, idx in loader:
            img = img.cuda()
            raws.append(model.forward_raw_features(img)[:, 0].float().cpu().numpy())
            comps.append(model.forward_features(img)[:, 0].float().cpu().numpy())
    print(f"forward done in {time.time() - t0:.1f}s", flush=True)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out,
        raw_cls=np.concatenate(raws),
        comp_cls=np.concatenate(comps),
        labels=labels,
        groups=groups,
        paths=np.asarray(paths),
        novel_classes=json.dumps(nc["classes"]),
        old_classes=json.dumps(oc["classes"]),
        corruption=args.corruption,
        severity=int(args.severity),
    )
    print("wrote", args.out, flush=True)


if __name__ == "__main__":
    main()
