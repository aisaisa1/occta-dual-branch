"""Per-layer source CLS statistics for multi-layer moment alignment (ML arm).

Same recipe as DOCO.obtain_src_stat (prompt-free model, timm eval transform, ImageNet train, entropy filter
ent < log(1000)/2 - 1), but features are the 12 per-layer CLS vectors of PromptViT.layers_cls_features
(FOA convention: block-i output normalised by block-(i+1).norm1; last layer by vit.norm). Deterministic sample:
N_PER_CLASS images per class drawn with a fixed seed. Output: E:/DOCO_SM/src_stats_ml.pt {mean[12,768], std[12,768], n}.
Sanity gate: layer-12 statistics vs DOCO's own train_info (300 shuffled samples) must agree closely.

  python -B -m research_integration.strong_method.src_stats
"""
import json
import math
import random
from pathlib import Path

from research_integration.geo_full_continual import run_geo as R  # installs the archived runtime first
from research_integration.hguc_e0 import update_e0 as e0  # sets HF offline cache before timm/hub import

import torch  # noqa: E402
import timm  # noqa: E402
from PIL import Image  # noqa: E402

import os
N_PER_CLASS = int(os.environ.get("SM_N_PER_CLASS", "2"))
OUT = Path("E:/DOCO_SM/src_stats_ml.pt") if N_PER_CLASS == 2 else Path(f"E:/DOCO_SM/src_stats_n{N_PER_CLASS}.pt")
SEED = 20261116
IMAGENET_TRAIN = Path(r"D:\datasets\DOCO\ImageNet\train")
P1_BOUNDARY0 = Path(r"E:\DOCO_PREPROCESSING\FULL_TABLE1_CLEAN\P1\places365\domains\00_gaussian_noise\boundary_state.pt")


def main():
    from research_integration.e0028_compat.stream_start import P1_DATA_DIR
    rt = R.rt
    if OUT.exists():
        raise FileExistsError(OUT)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    cfg, _ = rt.load_native_config("places365", "P1", OUT.parent / "gpu_logs", rt.Path(P1_DATA_DIR), False)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    base = e0.load_model(cfg.MODEL.ARCH, cfg.CKPT_DIR, cfg.CORRUPTION.DATASET, e0.ThreatModel.corruptions).cuda()
    model = e0.doco.configure_model(base, cfg)
    model.eval()
    tf = timm.data.create_transform(**timm.data.resolve_model_data_config(model.vit), is_training=False)
    rng = random.Random(SEED)
    files = []
    for c in sorted(p for p in IMAGENET_TRAIN.iterdir() if p.is_dir()):
        imgs = sorted(c.iterdir())
        files += rng.sample(imgs, N_PER_CLASS)
    feats, kept, max_rel = [], 0, 0.0
    thr = math.log(1000) / 2 - 1
    with torch.no_grad():
        for i in range(0, len(files), 64):
            x = torch.stack([tf(Image.open(f).convert("RGB")) for f in files[i:i + 64]]).cuda()
            raw = model.forward_raw_features(x)
            ent = -(raw_logits := model.vit.forward_head(raw)).softmax(1).mul(raw_logits.log_softmax(1)).sum(1)
            sel = ent < thr
            if sel.any():
                lay = model.layers_cls_features(x[sel]).view(int(sel.sum()), 12, -1)
                # layer-12 must equal the native raw CLS (vit.norm(x)[:,0]) used by DOCO
                rel = float((lay[:, -1] - raw[sel, 0]).norm() / raw[sel, 0].norm())
                max_rel = max(max_rel, rel)
                if rel > 1e-3:
                    raise RuntimeError(f"layer-12 CLS != native raw CLS (rel {rel})")
                feats.append(lay.double().cpu())
                kept += int(sel.sum())
    F = torch.cat(feats)
    std, mean = torch.std_mean(F, dim=0)
    ti = torch.load(P1_BOUNDARY0, map_location="cpu", weights_only=False)["train_info"]
    s_doco, m_doco = ti[0].double(), ti[1].double()
    chk = {"n_drawn": len(files), "n_kept": kept, "L12_vs_raw_max_rel": max_rel,
           "L12_mean_rel_err_vs_doco": float((mean[-1] - m_doco).norm() / m_doco.norm()),
           "L12_std_rel_err_vs_doco": float((std[-1] - s_doco).norm() / s_doco.norm()),
           "per_layer_mean_norm": [float(v) for v in mean.norm(dim=1)],
           "per_layer_std_norm": [float(v) for v in std.norm(dim=1)]}
    torch.save({"mean": mean.float(), "std": std.float(), "n": kept, "seed": SEED, "files_sha": R.sha.__name__}, OUT)
    (OUT.with_suffix(".json")).write_text(json.dumps(chk, indent=1), encoding="utf-8")
    print(json.dumps(chk, indent=1))


if __name__ == "__main__":
    main()
