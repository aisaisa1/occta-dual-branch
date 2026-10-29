"""Shared configuration for the native continual DOCO routing audit (S1/S2/S3)."""
import sys
from pathlib import Path

REPO = Path(r"C:\Users\s2\cl try\DOCO\imagenet")
CODE_DIR = Path(r"C:\Users\s2\cl try\DOCO\research_integration\code")
OUT_ROOT = Path(r"D:\DOCO_CONTINUAL_ROUTING_AUDIT")
OLD_AUDIT_CACHE = Path(r"D:\DOCO_ROUTING_AUDIT\cache")
DATA_DIR = Path(r"D:\datasets\DOCO")
CFG_PATH = REPO / "cfgs" / "ood_doco.yaml"

IMAGENET_C_CORRUPTIONS = [
    "gaussian_noise", "shot_noise", "impulse_noise", "defocus_blur", "glass_blur",
    "motion_blur", "zoom_blur", "snow", "frost", "fog",
    "brightness", "contrast", "elastic_transform", "pixelate", "jpeg_compression",
]
LAION_C_CORRUPTIONS = [
    "mosaic", "vertical_lines", "glitched", "luminance", "geometric_shapes", "sticker",
]
OOD_DATASETS = [
    "places365", "textures", "inaturalist", "sun", "ssb-hard", "ninco_ood_classes",
]

DOCO_HYPER = {
    "beta": 0.5,
    "prompt_num": 8,
    "ema_alpha": 0.999,
    "gmm_pool_size": 512,
    "batch_size": 64,
    "seed": 1,
    "steps": 50,
}

STREAMS = []
for ood in OOD_DATASETS:
    STREAMS.append({
        "stream_id": f"imagenet_c_{ood}",
        "benchmark": "imagenet_c",
        "ood_dataset": ood,
        "severity": 5,
        "corruptions": list(IMAGENET_C_CORRUPTIONS),
    })
for ood in OOD_DATASETS:
    STREAMS.append({
        "stream_id": f"laion_c_{ood}",
        "benchmark": "laion_c",
        "ood_dataset": ood,
        "severity": 3,
        "corruptions": list(LAION_C_CORRUPTIONS),
    })


def domain_id(benchmark, corruption, ood, severity):
    return f"{benchmark}_{corruption}_{ood}_sev{severity}"


def base_opts(benchmark, ood, severity, corruptions, num_id=5000, num_ood=5000):
    """YACS alternating key-value opts matching official launchers."""
    type_list = "[" + ", ".join(f"'{c}'" for c in corruptions) + "]"
    return [
        "CORRUPTION.ID_BENCHMARK", benchmark,
        "CORRUPTION.TYPE", type_list,
        "CORRUPTION.SEVERITY", f"[{severity}]",
        "CORRUPTION.OOD_DATASET", ood,
        "CORRUPTION.NUM_EX", str(num_id),
        "CORRUPTION.NUM_OOD_SAMPLES", str(num_ood),
        "TEST.BATCH_SIZE", str(DOCO_HYPER["batch_size"]),
        "OPTIM.DOCO_BETA", str(DOCO_HYPER["beta"]),
        "OPTIM.DOCO_PROMPT_NUM", str(DOCO_HYPER["prompt_num"]),
        "OPTIM.DOCO_EMA_ALPHA", str(DOCO_HYPER["ema_alpha"]),
        "OPTIM.DOCO_GMM_POOL_SIZE", str(DOCO_HYPER["gmm_pool_size"]),
        "RNG_SEED", str(DOCO_HYPER["seed"]),
    ]
