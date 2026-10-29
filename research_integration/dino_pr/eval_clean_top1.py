"""D0 gate K-2: matched-protocol clean top-1 on the benchmark ID identities.

Protocol (fixed before measuring):
  * identities = the NUM_EX=5000 leading entries of the native ImageFolder
    ordering of ImageNet-C gaussian_noise/5 (the D1/ImageNet-C stream's ID
    subset), verified to be byte-name-identical to the clean ImageNet val
    listing;
  * clean inputs = the uncorrupted ImageNet val originals, passed through the
    geometry ImageNet-C itself was built with: Resize(256, short side,
    bilinear) + CenterCrop(224). Geometry was identified empirically against
    severity-1 pixels (NCC 0.893 vs 0.493 for short-side-224 and 0.415 for
    squash-224);
  * normalization is checkpoint-native: ImageNet mean/std for the official
    DINOv2 one-layer head, 0.5/0.5 for the native ViT reference;
  * gate K-2: subset top-1 >= published ImageNet-1k linear top-1 of the
    released ViT-B/14 head (84.5%) - 2.0 pp = 82.5%.

Usage (repository root):
  python -B -m research_integration.dino_pr.eval_clean_top1 --model dinov2 \
      --manifest research_integration/dino_pr/weights_manifest.local.json \
      --num-ex 5000 --full-val --output-dir research_integration/dino_pr/results/d0_top1_001
  python -B -m research_integration.dino_pr.eval_clean_top1 --model native --num-ex 5000
"""
import argparse
import hashlib
import json
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")

import torch
from torch.utils.data import DataLoader, Dataset
from PIL import Image
from torchvision import transforms

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parents[1]
_DATA = Path(r"D:\datasets\DOCO")
_VAL = _DATA / "ImageNet" / "val"
_IC_REF = _DATA / "ImageNet-C" / "gaussian_noise" / "5"

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
NATIVE_MEAN = (0.5, 0.5, 0.5)
NATIVE_STD = (0.5, 0.5, 0.5)

OFFICIAL_REFERENCE = {
    "model": "DINOv2 ViT-B/14 (no registers), released one-layer ImageNet-1k linear head",
    "published_top1": 84.5,
    "source": (
        "research_integration/dino_pr/artifacts/dinov2/MODEL_CARD.md, "
        "Evaluation table: ImageNet-1k -> classif. (acc) -> linear"
    ),
    "gate": "K-2: clean top-1 on the 5,000 ID identities >= 84.5 - 2.0 pp",
    "gate_threshold": 82.5,
}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def imagefolder_order(root):
    """torchvision ImageFolder ordering: sorted classes, sorted file names."""
    root = Path(root)
    rows = []
    for cls in sorted(p.name for p in root.iterdir() if p.is_dir()):
        cdir = root / cls
        for name in sorted(os.listdir(cdir)):
            if name.lower().endswith((".jpg", ".jpeg", ".png")):
                rows.append((cls, name))
    return rows


def verify_identity_parity():
    ic = imagefolder_order(_IC_REF)
    clean = imagefolder_order(_VAL)
    if ic != clean:
        raise ValueError(
            "ImageNet-C and clean ImageNet val listings differ; identities are not "
            f"transferable (IC={len(ic)}, val={len(clean)})"
        )
    if len(clean) < 50000:
        raise ValueError(f"Only {len(clean)} clean val images")
    return clean, len(clean)


class CleanValImages(Dataset):
    """Class labels follow the native ImageFolder class ordering (sorted synsets)."""

    def __init__(self, identities, transform):
        self.identities = list(identities)
        self.transform = transform
        classes = sorted(p.name for p in _VAL.iterdir() if p.is_dir())
        self.cls_to_idx = {cls: i for i, cls in enumerate(classes)}

    def __len__(self):
        return len(self.identities)

    def __getitem__(self, index):
        cls, name = self.identities[index]
        with Image.open(_VAL / cls / name) as image:
            tensor = self.transform(image.convert("RGB"))
        return tensor, self.cls_to_idx[cls]


def build_transform(normalize_mean, normalize_std, geometry="short256_bilinear"):
    # Geometry variants exist only to identify the published evaluation protocol;
    # short256_bilinear is the geometry ImageNet-C itself was built with.
    interp = transforms.InterpolationMode.BILINEAR
    if geometry == "short256_bilinear":
        resize = [transforms.Resize(256, interpolation=interp), transforms.CenterCrop(224)]
    elif geometry == "short256_bicubic":
        resize = [transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC),
                  transforms.CenterCrop(224)]
    elif geometry == "short224_bilinear":
        resize = [transforms.Resize(224, interpolation=interp), transforms.CenterCrop(224)]
    elif geometry == "squash224":
        resize = [transforms.Resize((224, 224), interpolation=interp)]
    else:
        raise ValueError(f"Unknown geometry: {geometry}")
    return transforms.Compose(resize + [
        transforms.ToTensor(),
        transforms.Normalize(normalize_mean, normalize_std),
    ])


def run_eval(model, dataset, batch_size, num_workers, device):
    """Evaluate with explicit chunk labels (label == identity index)."""
    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers,
        pin_memory=True, drop_last=False,
    )
    correct1 = correct5 = seen = 0
    batch_times = []
    t0 = time.time()
    with torch.no_grad():
        for imgs, idx in loader:
            tb = time.time()
            logits = model(imgs.to(device, non_blocking=True))
            top5 = logits.topk(5, dim=1).indices
            labels = idx.to(device)
            correct1 += int((top5[:, 0] == labels).sum())
            correct5 += int((top5 == labels.unsqueeze(1)).any(1).sum())
            seen += int(labels.numel())
            if device.type == "cuda":
                torch.cuda.synchronize()
            batch_times.append(time.time() - tb)
    return {
        "n": seen,
        "top1": round(100.0 * correct1 / seen, 4),
        "top5": round(100.0 * correct5 / seen, 4),
        "elapsed_s": round(time.time() - t0, 1),
        "median_batch_s": round(float(sorted(batch_times)[len(batch_times) // 2]), 4),
        "batches": len(batch_times),
    }


def build_dino_model(manifest):
    from research_integration.dino_pr.loading import load_local_model
    model, evidence = load_local_model(manifest)
    return model.cuda().eval(), evidence


def build_native_model():
    if importlib_find("iopath") is None:
        # Pure-Python fallback only; appended last so the experiment env wins.
        sys.path.append(
            r"C:\Users\s2\cl try\DOCO\reproduction_setup\.runtime\mamba\envs\doco\Lib\site-packages"
        )
    sys.path.insert(0, str(_REPO / "research_integration" / "continual_routing_audit"))
    import continual_common as U
    import continual_config as CC
    from robustbench.model_zoo.enums import ThreatModel
    from robustbench.utils import load_model

    cfg, _args = U.load_cfg(
        CC.base_opts("imagenet_c", "places365", 5, CC.IMAGENET_C_CORRUPTIONS),
        Path(r"C:\Users\s2\AppData\Local\Temp") / f"d0_top1_{os.getpid()}",
    )
    model = load_model(
        cfg.MODEL.ARCH, cfg.CKPT_DIR, cfg.CORRUPTION.DATASET, ThreatModel.corruptions
    ).cuda().eval()
    return model, {"arch": cfg.MODEL.ARCH, "ckpt_dir": cfg.CKPT_DIR}


def importlib_find(name):
    import importlib.util
    return importlib.util.find_spec(name)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=["dinov2", "native"], required=True)
    p.add_argument("--manifest", default=str(_HERE / "weights_manifest.local.json"))
    p.add_argument("--num-ex", type=int, default=5000)
    p.add_argument("--full-val", action="store_true")
    p.add_argument("--geometry", default="short256_bilinear",
                   choices=["short256_bilinear", "short256_bicubic",
                            "short224_bilinear", "squash224"])
    p.add_argument("--spread", type=int, default=0,
                   help="0 = the leading NUM_EX identities (the benchmark ID subset); "
                        "k>0 = NUM_EX identities evenly spaced across the whole val set")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--output-dir", default=str(_HERE / "results" / "d0_top1_001"))
    args = p.parse_args()

    all_ids, n_total = verify_identity_parity()
    if args.spread:
        last = n_total - 1
        identities = [
            all_ids[round(i * last / (args.num_ex - 1))] for i in range(args.num_ex)
        ]
        selection = f"evenly spaced {args.num_ex} identities across all {n_total}"
    else:
        identities = all_ids[:args.num_ex]
        selection = (f"leading {args.num_ex} identities in native ImageFolder order "
                     "(the benchmark ID subset)")
    transform = build_transform(
        IMAGENET_MEAN if args.model == "dinov2" else NATIVE_MEAN,
        IMAGENET_STD if args.model == "dinov2" else NATIVE_STD,
        args.geometry,
    )
    device = torch.device("cuda")

    if not torch.cuda.is_available():
        print(json.dumps({"status": "NO_GPU", "gpu_used": False}))
        return 2

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = "" if (args.geometry == "short256_bilinear" and not args.spread) else (
        f"_{args.geometry}" + (f"_spread{args.num_ex}" if args.spread else "")
    )
    out_path = out_dir / f"top1_{args.model}{suffix}.json"
    if out_path.exists():
        print(json.dumps({"status": "EXISTS", "path": str(out_path)}))
        return 3

    t_build = time.time()
    if args.model == "dinov2":
        model, model_evidence = build_dino_model(args.manifest)
        model_evidence = {"manifest": str(Path(args.manifest).resolve()),
                          "manifest_sha256": sha256_file(args.manifest),
                          "source_commit": model_evidence.get("source_commit")}
    else:
        model, model_evidence = build_native_model()
    build_s = time.time() - t_build
    torch.cuda.reset_peak_memory_stats()

    subset = CleanValImages(identities, transform)
    subset_result = run_eval(
        model, subset, args.batch_size, args.num_workers, device
    )
    peak_subset_mib = torch.cuda.max_memory_allocated() / 1024 ** 2

    full_result = None
    if args.full_val:
        full = CleanValImages(all_ids, transform)
        full_result = run_eval(model, full, args.batch_size, args.num_workers, device)
        peak_subset_mib = max(peak_subset_mib, torch.cuda.max_memory_allocated() / 1024 ** 2)

    is_gate_run = args.geometry == "short256_bilinear" and not args.spread
    threshold = OFFICIAL_REFERENCE["gate_threshold"]
    gate_pass = bool(subset_result["top1"] >= threshold) if is_gate_run else None
    status = ("K2_PASS" if gate_pass else "K2_FAIL") if is_gate_run else "K2_PROTOCOL_PROBE"

    report = {
        "status": status,
        "gate": "K-2 clean top-1 >= official linear top-1 - 2 pp (gate runs only)",
        "model": args.model,
        "gpu_used": True,
        "device": torch.cuda.get_device_name(0),
        "protocol": {
            "identities": selection + ", verified name-identical to ImageNet/val",
            "n_identities": len(identities),
            "clean_source": str(_VAL),
            "geometry": args.geometry,
            "geometry_notes": (
                "short256_bilinear = the geometry ImageNet-C was built with, identified "
                "empirically at severity 1 (NCC 0.893 vs 0.493 short-side-224 and 0.415 "
                "squash-224); other geometries exist only to identify the published "
                "protocol"
            ),
            "normalization": "ImageNet mean/std" if args.model == "dinov2" else "0.5/0.5",
            "batch_size": args.batch_size,
            "num_workers": args.num_workers,
            "labels": "class index in the sorted-synset native map (identical to "
                      "CustomImageFolder targets)",
        },
        "official_reference": OFFICIAL_REFERENCE,
        "subset": subset_result,
        "full_val": full_result,
        "gate_threshold": threshold,
        "gate_pass": gate_pass,
        "margin_pp": None if gate_pass is None else round(subset_result["top1"] - threshold, 3),
        "model_evidence": model_evidence,
        "versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "torchvision": __import__("torchvision").__version__,
            "timm": __import__("timm").__version__,
            "executable": sys.executable,
        },
        "build_s": round(build_s, 1),
        "peak_allocated_mib": round(peak_subset_mib, 1),
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "script": str(Path(__file__).resolve()),
        "script_sha256": sha256_file(Path(__file__).resolve()),
    }
    with open(out_path, "x", encoding="utf-8") as f:
        f.write(json.dumps(report, indent=2))
    print(json.dumps({
        "status": report["status"],
        "model": args.model,
        "geometry": args.geometry,
        "selection": selection,
        "top1_sample": subset_result["top1"],
        "top5_sample": subset_result["top5"],
        "top1_full_val": None if full_result is None else full_result["top1"],
        "threshold": threshold,
        "out": str(out_path),
    }, indent=2))
    if not is_gate_run:
        return 0
    return 0 if gate_pass else 1


if __name__ == "__main__":
    sys.exit(main())
