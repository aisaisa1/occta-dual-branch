"""PART 20 X14 / X16 (PREREG C.9): one forward of the 300 source images of PACE_FINAL/10_k2_plugin/source300_list.csv
(sha256 per file checked) through
  - the source ViT-B/16 (timm vit_base_patch16_224, = K2 head, as k2_plugin/source_moments.py) with the P1 transform
    (Resize 256, CenterCrop 224, ToTensor, Normalize 0.5/0.5) -> logits (X16 source-moment subsets);
  - DINOv2-L lc (official, local hub) with its official transform (shared_trunk.run_st.dino_transform) -> logits and the true
    head input (forward hook on linear_head) for the X14 G-lin check.
Writes $VRDD_5080_ROOT/PART20/source300_logits.npz (not committed) and 28_k2_second_backbone/source300_report.json.
  python -B -m research_integration.port_5080.pace_final.part20_source300
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from research_integration.port_5080.pace_final import part20_k2x as X
from research_integration.shared_trunk import prompt_dino as PD
from research_integration.shared_trunk.run_st import dino_transform


def main():
    import timm
    from torchvision import transforms as T
    lst = X.MIR / "10_k2_plugin/source300_list.csv"
    rows = list(csv.DictReader(open(lst)))
    root = Path(os.environ["VRDD_DATA_ROOT"])
    paths = [root / r["path"] for r in rows]
    bad = [str(p) for p, r in zip(paths, rows) if hashlib.sha256(p.read_bytes()).hexdigest() != r["sha256"]]
    if bad:
        raise SystemExit(f"sha256 mismatch: {bad[:3]}")
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = timm.create_model("vit_base_patch16_224", pretrained=True).to(dev).eval()
    head_ok = bool(np.array_equal(m.head.weight.detach().double().cpu().numpy(), X.W) and np.array_equal(m.head.bias.detach().double().cpu().numpy(), X.B))
    tf = T.Compose([T.Resize(256), T.CenterCrop(224), T.ToTensor(), T.Normalize((0.5,) * 3, (0.5,) * 3)])
    x = torch.stack([tf(Image.open(p).convert("RGB")) for p in paths])
    with torch.no_grad():
        zv = torch.cat([m(x[j:j + 50].to(dev)).float().cpu() for j in range(0, 300, 50)]).numpy()
    del m
    dm = PD.load_dinov2_lc_local().to(dev).eval()
    head = dm.linear_head
    feats = []
    hk = head.register_forward_hook(lambda mod, i, o: feats.append(i[0].detach().double().cpu()))
    dtf = dino_transform()
    xd = torch.stack([dtf(Image.open(p).convert("RGB")) for p in paths])
    with torch.no_grad():
        zd = torch.cat([dm(xd[j:j + 50].to(dev)).float().cpu() for j in range(0, 300, 50)]).numpy()
    hk.remove()
    fd = torch.cat(feats).numpy()
    WD = head.weight.detach().double().cpu().numpy(); bD = head.bias.detach().double().cpu().numpy()
    out = Path(os.environ["VRDD_5080_ROOT"]) / "PART20"; out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "source300_logits.npz", vit_p1=zv, dino=zd, dino_head_in=fd.astype(np.float32), WD=WD, bD=bD)
    lin = np.linalg.norm(fd @ WD.T + bD - zd.astype(np.float64), axis=1) / np.linalg.norm(zd, axis=1)
    rep = {"device": dev, "vit_head_equals_K2": head_ok, "dino_head_shape": list(WD.shape), "dino_head_rank": int(np.linalg.matrix_rank(WD)),
           "G_lin_source_rel_max": float(lin.max()), "G_lin_frac_le_1e-4": float((lin <= 1e-4).mean()),
           "list_sha256": hashlib.sha256(lst.read_bytes()).hexdigest()}
    d = X.MIR / "28_k2_second_backbone"; d.mkdir(parents=True, exist_ok=True)
    (d / "source300_report.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep))


if __name__ == "__main__":
    main()
