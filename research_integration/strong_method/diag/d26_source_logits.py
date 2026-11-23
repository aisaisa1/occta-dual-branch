"""d26a: source-only (unadapted) ViT-B augreg2 logits on a fixed subset of the Places365 IN-C open-set stream (CPU).
Subset: batches 0,10,...,150 of every domain (16 x 64 = 1024 samples, P1 sample order). Transform = P1 (e0028_compat
p1_build_eval_transform: CenterCrop 224, ToTensor, Normalize 0.5/0.5; first attempt with the timm eval resize failed parity). Parity gate: predictions equal the
recorded source-only predictions (E:/DOCO_BASELINE_RECOVERY/source_only_preds.npz, timm_p1_p1_0.5) on the 3 domains
that have them. Output logs/d26_source_logits.npz.
  CUDA_VISIBLE_DEVICES=-1 <doco python> -B research_integration/strong_method/diag/d26_source_logits.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

R = Path(__file__).resolve().parents[3]
CKPT = R / ("reproduction_setup/.runtime/hf-cache/hub/models--timm--vit_base_patch16_224.augreg2_in21k_ft_in1k/"
            "snapshots/063c6c38a5d8510b2e57df480445e94b231dad2c/model.safetensors")
CORR = ["gaussian_noise", "shot_noise", "impulse_noise", "defocus_blur", "glass_blur", "motion_blur", "zoom_blur", "snow",
        "frost", "fog", "brightness", "contrast", "elastic_transform", "pixelate", "jpeg_compression"]
BATCHES = list(range(0, 156, 10))


def main():
    import timm
    from safetensors.torch import load_file
    torch.set_grad_enabled(False)
    m = timm.create_model("vit_base_patch16_224.augreg2_in21k_ft_in1k", pretrained=False)
    m.load_state_dict(load_file(str(CKPT))); m.eval()
    from torchvision import transforms as T  # P1 = e0028_compat p1_build_eval_transform
    tf = T.Compose([T.CenterCrop(224), T.ToTensor(), T.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])
    print(tf)
    z = np.load(R / "research_integration/port_5080/p1_samples/places365.npz")
    ref = np.load("E:/DOCO_BASELINE_RECOVERY/source_only_preds.npz")
    idx = np.concatenate([np.arange(b * 64, (b + 1) * 64) for b in BATCHES])
    out, gate = {"idx": idx}, {}
    for i, c in enumerate(CORR):
        key = f"{i:02d}_{c}"
        paths = z[f"{key}__paths"]
        L = []
        for s in range(0, len(idx), 64):
            x = torch.stack([tf(Image.open(paths[j]).convert("RGB")) for j in idx[s:s + 64]])
            L.append(m(x).numpy().astype(np.float32))
        L = np.concatenate(L)
        out[key] = L.astype(np.float16)
        rk = f"timm_p1_p1_0.5_{c}"
        if rk in ref.files:
            gate[c] = float((L.argmax(1) == ref[rk][idx]).mean())
            if gate[c] < 0.999:
                raise SystemExit(f"parity FAIL early on {c}: {gate[c]}")
        print(key, "done", gate.get(c, ""), flush=True)
    np.savez_compressed(R / "research_integration/strong_method/logs/d26_source_logits.npz", **out)
    (R / "research_integration/strong_method/logs/d26_source_parity.json").write_text(json.dumps(gate, indent=1))
    print("PARITY", gate)
    if not all(v >= 0.999 for v in gate.values()):
        raise SystemExit("parity FAIL")


if __name__ == "__main__":
    main()
