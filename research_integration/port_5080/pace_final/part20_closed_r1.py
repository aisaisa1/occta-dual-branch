"""PART 20 closed-set gap audit, R1 (AUDIT_CLOSED_GAP.md §5): source ViT-B/16, no adaptation, crop geometry x input normalisation
on the Part 3 sample lists of IN-A / IN-R / IN-Sketch. Writes 20_part20/closed_r1.json."""
import json
import time

import numpy as np
import timm
import torch
from PIL import Image
from torchvision import transforms as T

from research_integration.port_5080 import build_p1 as B
from research_integration.port_5080 import linux_paths as LP
from research_integration.port_5080 import p3_common as C
from research_integration.port_5080.pace_final import part20_k2x as X

REF = {"imagenet_a": 39.90, "imagenet_r": 33.96, "imagenet_sketch": 26.28}
PAPER = {"imagenet_a": 28.1, "imagenet_r": 43.6, "imagenet_sketch": 46.6}
GEO = {"crop": [T.CenterCrop(224)], "resize": [T.Resize(256), T.CenterCrop(224)]}


class DS(torch.utils.data.Dataset):
    def __init__(self, p, y):
        self.p, self.y = p, y
        self.tf = {g: T.Compose(v + [T.ToTensor()]) for g, v in GEO.items()}

    def __len__(self):
        return len(self.p)

    def __getitem__(self, i):
        im = Image.open(LP.to_linux(self.p[i])).convert("RGB")
        return self.tf["crop"](im), self.tf["resize"](im), int(self.y[i])


def main():
    assert LP.sha256(B.CHECKPOINT) == B.CHECKPOINT_SHA256
    net = timm.create_model("vit_base_patch16_224", pretrained=False, checkpoint_path=str(B.CHECKPOINT)).cuda().eval()
    acc, t0 = {}, time.time()
    for ds in REF:
        (v,) = C.load_lists(ds).values()
        hit = {}
        with torch.no_grad():
            for a, b, y in torch.utils.data.DataLoader(DS(v["paths"], v["labels"]), batch_size=64, num_workers=8):
                for g, x in (("crop", a.cuda()), ("resize", b.cuda())):
                    for n, z in (("none", x), ("P1", (x - 0.5) / 0.5)):
                        hit.setdefault((g, n), []).append((net(z).argmax(1).cpu() == y).numpy())
        for k, h in hit.items():
            h = np.concatenate(h); assert len(h) == 5000
            acc[f"{ds}|{k[0]}|{k[1]}"] = 100 * float(h.mean())
    gate = {d: abs(acc[f"{d}|crop|P1"] - r) for d, r in REF.items()}
    dist = {f"{g}|{n}": {d: acc[f"{d}|{g}|{n}"] - PAPER[d] for d in REF} for g in GEO for n in ("none", "P1")}
    full = any(all(abs(x) <= 3 for x in dist[f"resize|{n}"].values()) for n in ("none", "P1"))
    part = any(all(abs(dist[f"resize|{n}"][d]) < abs(dist[f"crop|{n}"][d]) for d in REF) for n in ("none", "P1"))
    res = {"commit": X.git_head(), "seconds": time.time() - t0, "acc": acc, "gate_abs_diff": gate, "gate_pass": max(gate.values()) <= 0.05,
           "diff_to_paper": dist, "verdict": "supported" if full else "partly supported" if part else "not supported"}
    (X.MIR / "20_part20/closed_r1.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
