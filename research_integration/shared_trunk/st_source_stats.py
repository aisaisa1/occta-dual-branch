"""PROTOCOL_ST1 G0c: DOCO source statistics in DINOv2-L space (5080, GPU). DOCO's own rule (obtain_src_stat): raw
(unprompted) forward of ImageNet-TRAIN images with the model's eval transform; keep images whose raw-logit entropy is
< log(1000)/2 - 1; the first 300 kept CLS vectors (final norm) -> train_info = torch.std_mean(dim=0).
Image order: deterministic instead of DataLoader(shuffle=True) (torch-version independent): all files of
$VRDD_DATA_ROOT/ImageNet/train sorted, numpy RandomState(0) permutation. Writes $ST_ROOT/src_stats_dino_l14.pt + .json.
  python -B -m research_integration.shared_trunk.st_source_stats
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

from research_integration.shared_trunk import prompt_dino as PD  # noqa: E402
from research_integration.shared_trunk.run_st import dino_transform, sha_file  # noqa: E402


def main():
    root = Path(os.environ.get("ST_ROOT") or (Path(os.environ["VRDD_WORK_ROOT"]) / "DOCO_ST"))
    root.mkdir(parents=True, exist_ok=True)
    tr_dir = Path(os.environ["VRDD_DATA_ROOT"]) / "ImageNet" / "train"
    if not tr_dir.is_dir():
        raise SystemExit(f"BLOCKED: no ImageNet train at {tr_dir}")
    classes = sorted(d.name for d in os.scandir(tr_dir) if d.is_dir())
    if len(classes) != 1000:
        raise SystemExit(f"BLOCKED: {len(classes)} class folders")
    files = [str(Path(c) / f) for c in classes for f in sorted(os.listdir(tr_dir / c))]
    order = np.random.RandomState(0).permutation(len(files))
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    lc = PD.load_dinov2_lc_local().cuda().eval()
    trunk = PD.SharedTrunk(lc, 24, max_rows=128)
    fac = PD.DinoFacade(lc).cuda()
    tf = dino_transform()
    thr = math.log(1000) / 2 - 1
    feats, used, seen = [], [], 0
    with torch.no_grad():
        for s in range(0, len(order), 64):
            idx = order[s:s + 64]
            x = torch.stack([tf(Image.open(tr_dir / files[i]).convert("RGB")) for i in idx]).cuda()
            trunk.clear()
            raw = trunk.get(x)[2]
            lg = fac.forward_head(raw)
            ent = -(lg.softmax(1) * lg.log_softmax(1)).sum(1)
            keep = torch.where(ent < thr)[0]
            seen += len(idx)
            feats.append(raw[keep, 0].float().cpu()); used += [files[idx[j]] for j in keep.tolist()]
            if sum(f.shape[0] for f in feats) >= 300:
                break
    F = torch.cat(feats)[:300]
    std, mean = torch.std_mean(F, dim=0)
    out = root / "src_stats_dino_l14.pt"
    torch.save({"std": std, "mean": mean, "n": 300, "files": used[:300]}, out)
    meta = {"sha256": sha_file(out), "n": 300, "seen": seen, "threshold": thr,
            "files_sha256": hashlib.sha256("\n".join(used[:300]).encode()).hexdigest(),
            "rule": "DOCO obtain_src_stat entropy rule, deterministic RandomState(0) order over sorted ImageNet/train"}
    (root / "src_stats_dino_l14.json").write_text(json.dumps(meta, indent=1))
    print("SRC OK", json.dumps(meta))


if __name__ == "__main__":
    main()
