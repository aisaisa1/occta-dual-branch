"""PART 10 source moments (A10 primary = A0-matched). 300 ImageNet TRAIN images drawn with a fixed seed (RandomState(0)
over the sorted ImageFolder of $VRDD_DATA_ROOT/ImageNet/train); list with sha256 -> PACE_FINAL/10_k2_plugin/source300_list.csv.
Source model = the native one (timm vit_base_patch16_224 pretrained, as robustbench 'Standard_VITB'; no adaptation).
f = W+(z - b) with K2's head (final_tables_k2.W, B, PINV), moments mu = mean, sigma = std (ddof 1, as torch.std_mean in
DOCO's train_info). Transforms: A0 = Resize 256 + CenterCrop 224 + ToTensor (robustbench 'Res256Crop224', no extra
Normalize, as the native A0 target pipeline); P1 = same + Normalize(0.5, 0.5). Sanity value:
||mu(P1, new list) - mu(3060 file)|| / ||sigma(3060 file)||. Head gate: model head == K2's (W, b) bitwise.
Writes $K2P_ROOT/source_moments.npz (not committed) and PACE_FINAL/10_k2_plugin/source_moments_report.md.
"""
import csv
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from research_integration.strong_method.diag import final_tables_k2 as FK  # noqa: E402

OUTD = REPO / "research_integration/port_5080/PACE_FINAL/10_k2_plugin"
K2P = Path(os.environ.get("K2P_ROOT", str(Path(os.environ["VRDD_5080_ROOT"]) / "K2_PLUGIN")))


def main():
    import timm
    from PIL import Image
    from torchvision import datasets, transforms as T
    root = Path(os.environ["VRDD_DATA_ROOT"]) / "ImageNet" / "train"
    ds = datasets.ImageFolder(str(root))
    idx = np.sort(np.random.RandomState(0).choice(len(ds), 300, replace=False))
    rows = []
    for i in idx:
        p, c = ds.samples[i]
        rows.append({"index": int(i), "class": int(c), "path": str(Path(p).relative_to(root.parent.parent)),
                     "sha256": hashlib.sha256(Path(p).read_bytes()).hexdigest()})
    OUTD.mkdir(parents=True, exist_ok=True)
    with open(OUTD / "source300_list.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n"); w.writeheader(); w.writerows(rows)
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    m = timm.create_model("vit_base_patch16_224", pretrained=True).cuda().eval()
    head_ok = bool(np.array_equal(m.head.weight.detach().double().cpu().numpy(), FK.W) and
                   np.array_equal(m.head.bias.detach().double().cpu().numpy(), FK.B))
    base = [T.Resize(256), T.CenterCrop(224), T.ToTensor()]
    tfs = {"A0": T.Compose(base), "P1": T.Compose(base + [T.Normalize((0.5,) * 3, (0.5,) * 3)])}
    res = {}
    for name, tf in tfs.items():
        x = torch.stack([tf(Image.open(ds.samples[i][0]).convert("RGB")) for i in idx])
        with torch.no_grad():
            z = torch.cat([m(x[j:j + 50].cuda()).float().cpu() for j in range(0, 300, 50)]).numpy()
        f = (z.astype(np.float64) - FK.B) @ FK.PINV.T
        res[name] = {"mu": f.mean(0), "sd": f.std(0, ddof=1)}
    np.savez(K2P / "source_moments.npz", mu_A0=res["A0"]["mu"], sd_A0=res["A0"]["sd"], mu_P1=res["P1"]["mu"], sd_P1=res["P1"]["sd"])
    s3 = FK.SD_SRC; m3 = FK.MU_SRC
    rep = {"head_equals_K2_W_b": head_ok,
           "sanity_mu_P1new_vs_3060_rel": float(np.linalg.norm(res["P1"]["mu"] - m3) / np.linalg.norm(s3)),
           "sd_P1new_vs_3060_median_ratio": float(np.median(res["P1"]["sd"] / s3)),
           "mu_A0_vs_3060_rel": float(np.linalg.norm(res["A0"]["mu"] - m3) / np.linalg.norm(s3)),
           "sd_A0_vs_3060_median_ratio": float(np.median(res["A0"]["sd"] / s3)),
           "list_sha256": hashlib.sha256((OUTD / "source300_list.csv").read_bytes()).hexdigest()}
    L = ["# PART 10 source moments (A10)", "",
         "300 ImageNet train images (RandomState(0), list `source300_list.csv`), native source ViT-B/16 (timm "
         "vit_base_patch16_224 = robustbench Standard_VITB), f = W⁺(z − b) with K2's head, σ with ddof 1.", "",
         "- A0 transform (primary): Resize 256 + CenterCrop 224 + ToTensor (robustbench Res256Crop224, no extra Normalize).",
         "- P1 transform (sanity): the same + Normalize(0.5, 0.5).", "",
         "| quantity | value |", "|---|---|"] + [f"| {k} | {v} |" for k, v in rep.items()] + [
         "", "The transported `source_stats_3060.pt` (DOCO train_info) is the secondary moment set (sensitivity row only).", ""]
    (OUTD / "source_moments_report.md").write_text("\n".join(L))
    print(json.dumps(rep))
    if not head_ok:
        sys.exit(5)


if __name__ == "__main__":
    main()
