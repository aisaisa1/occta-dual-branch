"""D1 arm registry and per-arm preprocessing, source statistics and controls.

One row per experiment-plan §4.10. Nothing here edits baseline files: target
preprocessing is swapped by replacing one function on the imported ``octta_data``
module inside this process, and the source-only (FRZ) control replaces ``forward``
on the constructed DOCO instance.
"""
import hashlib
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import transforms

from .preprocessing import IMAGENET_MEAN, IMAGENET_STD, build_preprocess

NATIVE_MEAN = (0.5, 0.5, 0.5)
NATIVE_STD = (0.5, 0.5, 0.5)

# backbone: which classifier is wrapped; frozen: no prompt and no update;
# target_norm: target-input normalization (the §4.10 column); env: launcher env.
ARMS = {
    "V-NAT": {"backbone": "native", "frozen": False, "target_norm": None,
              "env": "doco", "role": "native comparator"},
    "V-NRM": {"backbone": "native", "frozen": False, "target_norm": "native05",
              "env": "doco", "role": "preprocessing control on baseline"},
    "V-FRZ": {"backbone": "native", "frozen": True, "target_norm": None,
              "env": "doco", "role": "source-only baseline control"},
    "D-NRM": {"backbone": "dinov2", "frozen": False, "target_norm": "imagenet",
              "env": "ananc", "role": "primary PR arm"},
    "D-NAT": {"backbone": "dinov2", "frozen": False, "target_norm": None,
              "env": "ananc", "role": "preprocessing negative control"},
    "D-FRZ": {"backbone": "dinov2", "frozen": True, "target_norm": "imagenet",
              "env": "ananc", "role": "source-only DINOv2 control"},
}

DOC_SITE_PACKAGES = (
    r"C:\Users\s2\cl try\DOCO\reproduction_setup\.runtime\mamba\envs\doco\Lib\site-packages"
)


def spec(arm):
    if arm not in ARMS:
        raise ValueError(f"Unknown arm {arm!r}; expected one of {sorted(ARMS)}")
    return dict(ARMS[arm], arm=arm)


def _norm_pair(target_norm):
    if target_norm is None:
        return None
    if target_norm == "native05":
        return NATIVE_MEAN, NATIVE_STD
    if target_norm == "imagenet":
        return IMAGENET_MEAN, IMAGENET_STD
    raise ValueError(f"Unknown target normalization {target_norm!r}")


def target_transform(arm):
    """Arm target input: native geometry (already-224 benchmark inputs) + normalization."""
    steps = [transforms.CenterCrop(224), transforms.ToTensor()]
    stats = _norm_pair(spec(arm)["target_norm"])
    if stats is not None:
        steps.append(transforms.Normalize(*stats))
    return transforms.Compose(steps)


def target_transform_spec(arm):
    s = spec(arm)
    return {
        "geometry": "CenterCrop(224) + ToTensor on benchmark inputs (native, already 224x224)",
        "normalization": "none (native)" if s["target_norm"] is None else (
            "0.5/0.5" if s["target_norm"] == "native05" else "ImageNet mean/std"),
        "note": ("native benchmark target pipeline performs no normalization; V-NRM "
                 "adds 0.5/0.5, D-NRM/D-FRZ add ImageNet stats, D-NAT adds none"),
    }


def install_target_transform(arm):
    """Instance-of-process override of the target transform builder (plan §4.9)."""
    import octta_data

    original = octta_data._build_eval_transform
    built = target_transform(arm)

    def _arm_eval_transform(cfg):
        adaptation = str(getattr(cfg.MODEL, "ADAPTATION", "")).lower()
        if adaptation == "stamp":
            raise ValueError("D1 arms do not support the STAMP multi-view path")
        return built

    octta_data._build_eval_transform = _arm_eval_transform
    return original


def source_transform(arm, prompt_model):
    """Source input for the pinned candidate manifest (§4.5): 224 geometry, per-arm norm."""
    s = spec(arm)
    if s["backbone"] == "dinov2":
        return build_preprocess()  # CenterCrop(224) + ImageNet stats (D0-locked)
    import timm
    from .preprocessing import _rgb
    data_config = timm.data.resolve_model_data_config(prompt_model.vit)
    base = timm.data.create_transform(**data_config, is_training=False)
    # Manifest images include grayscale LAION entries; the timm transform
    # normalizes 3-channel tensors only, so convert to RGB first.
    return transforms.Compose([transforms.Lambda(_rgb)] + list(base.transforms))


def source_transform_spec(arm, prompt_model):
    s = spec(arm)
    if s["backbone"] == "dinov2":
        return "RGB + CenterCrop(224) + ToTensor + Normalize(ImageNet mean/std)"
    import timm
    data_config = timm.data.resolve_model_data_config(prompt_model.vit)
    return ("RGB + timm create_transform(is_training=False) resolved from the native vit "
            f"(mean={tuple(data_config.get('mean', ()))}, "
            f"std={tuple(data_config.get('std', ()))}, "
            f"input_size={data_config.get('input_size')})")


def pinned_source_stats(prompt_model, arm, source_manifest, count=300):
    """Shared pinned candidate order for every arm (§4.5); accepted IDs are model-dependent.

    Returns (moments, evidence). ``moments`` is the (std, mean) tuple DOCO expects.
    """
    from .inputs import ManifestImages
    from .source import compute_source_statistics

    manifest = Path(source_manifest).resolve()
    dataset = ManifestImages(manifest, source=True)
    transform = source_transform(arm, prompt_model)
    dataset.transform = transform
    generator = torch.Generator()
    generator.manual_seed(1)
    loader = DataLoader(
        dataset, batch_size=64, shuffle=False, num_workers=0, generator=generator,
    )
    moments, evidence = compute_source_statistics(prompt_model, loader, count=count)
    evidence = dict(evidence)
    if spec(arm)["backbone"] == "native":
        evidence["space"] = "raw_cls_768"
    evidence["feature_dim"] = int(moments[0].shape[0])
    evidence["source_transform"] = source_transform_spec(arm, prompt_model)
    evidence["source_manifest"] = str(manifest)
    evidence["source_manifest_sha256"] = sha256_file(manifest)
    evidence["candidate_order"] = "pinned manifest, DataLoader shuffle=False, generator seed 1"
    return moments, evidence


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# source-only (FRZ) control
# ---------------------------------------------------------------------------

def install_source_only(doco_model):
    """FRZ forward: native routing evidence, uniform unprompted readout, no update.

    Routing keeps its native mechanics (raw features, FIFO 512, KMeans K=2) so
    FR_S/FA_U/AUROC_route stay comparable; ``adapted_prompt_stats`` is never set,
    bootstrap/refine are never called, and every sample reads out from the frozen
    unprompted classifier (§7.2 arm F: no update mask, uniform readout).
    """
    split_batch = doco_model._split_batch

    def forward_source_only(x):
        split_info = split_batch(x)
        with torch.no_grad():
            raw_features = doco_model.model.forward_raw_features(x)
            logits = doco_model.model.vit.forward_head(raw_features)
        zero = torch.zeros((), device=x.device, dtype=torch.float32)
        return logits, zero, zero, zero, split_info["id_mask"]

    doco_model.forward = forward_source_only
    doco_model.d1_source_only = True
    return doco_model


# ---------------------------------------------------------------------------
# adaptation telemetry (passive instance wrappers)
# ---------------------------------------------------------------------------

def install_prompt_telemetry(doco_model):
    """Prompt-gradient norms and per-call prompt movement, recorded passively."""
    record = {"grad_norms": [], "prompt_delta_l2": []}

    orig_build = doco_model._build_prompt_optimizer

    def build_with_telemetry(*args, **kwargs):
        optimizer = orig_build(*args, **kwargs)
        original_zero_grad = optimizer.zero_grad

        def zero_grad_telemetry(*a, **k):
            grad = doco_model.model.prompts.grad
            if grad is not None:
                record["grad_norms"].append(float(grad.detach().float().norm()))
            return original_zero_grad(*a, **k)

        optimizer.zero_grad = zero_grad_telemetry
        return optimizer

    doco_model._build_prompt_optimizer = build_with_telemetry

    for name in ("_bootstrap_new_prompt", "_refine_existing_prompt"):
        original = getattr(doco_model, name)

        def wrapped(*a, _orig=original, **k):
            before = doco_model.model.prompts.detach().float().clone()
            out = _orig(*a, **k)
            after = doco_model.model.prompts.detach().float()
            record["prompt_delta_l2"].append(float((after - before).norm()))
            return out

        setattr(doco_model, name, wrapped)

    return record


def telemetry_summary(record):
    grads = record["grad_norms"]
    deltas = record["prompt_delta_l2"]
    summary = {
        "grad_steps": len(grads),
        "grad_norm_mean": _mean(grads),
        "grad_norm_max": max(grads) if grads else None,
        "adapt_calls": len(deltas),
        "prompt_delta_l2_sum": float(sum(deltas)) if deltas else None,
        "prompt_delta_l2_max": max(deltas) if deltas else None,
    }
    return summary


def _mean(values):
    return float(sum(values) / len(values)) if values else None
