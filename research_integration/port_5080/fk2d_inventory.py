"""F+K2+DINOv2 on the 5080: inventory before any GPU work (CPU only, read-only). Writes
research_integration/port_5080/FK2D_INVENTORY.json and prints what is complete, what is missing, and a GPU-hour estimate.
  python -B -m research_integration.port_5080.fk2d_inventory
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from research_integration.port_5080 import linux_paths as LP

REPO = Path(__file__).resolve().parents[2]
LISTS = REPO / "research_integration/port_5080/p1_samples"
ST = ["places365", "textures", "inaturalist", "sun", "ssb_hard", "ninco"]
TAGS = {1: "main", 2: "seed2", 3: "seed3"}
P1 = Path(os.environ["VRDD_P1_ROOT"]); RUNS = Path(os.environ["VRDD_WORK_ROOT"]) / "DOCO_SM" / "runs"
CLOSED_RUNS = Path(os.environ.get("VRDD_5080_ROOT", "/nonexistent")) / "work_closed" / "DOCO_SM" / "runs"
CLOSED_P1 = Path(os.environ.get("VRDD_P1_CLOSED", str(Path(os.environ["VRDD_WORK_ROOT"]) / "P1CLOSED" / "P1")))
DINO = Path(os.environ.get("DB0_OUT", "/media/aisya/Data/DOCO_5080/DB0")) / "dinov2_l14_lc"
SEC_DOMAIN, SEC_P1_DOMAIN, SEC_DINO_DOMAIN = 106.0, 110.0, 60.0   # measured/assumed 5080 seconds per domain


def ncomplete(root, tag, st, arm):
    d = root / tag / st / arm
    return sum((d / k / "COMPLETE.json").is_file() for k in (os.listdir(d) if d.is_dir() else []))


def main():
    inv = {"streams": {}, "closed": {}, "env": {k: os.environ.get(k) for k in ("VRDD_DATA_ROOT", "VRDD_P1_ROOT", "VRDD_WORK_ROOT", "VRDD_5080_ROOT", "DB0_OUT", "ST_TORCH_HOME")}}
    todo = {"build_p1": [], "runs": [], "dino": []}
    for st in ST:
        z = np.load(LISTS / f"{st}.npz")
        keys = sorted({k.split("__")[0] for k in z.files if k.endswith("__paths")})
        miss = [k for k in keys for p in (z[f"{k}__paths"][0], z[f"{k}__paths"][-1]) if not LP.to_linux(p).is_file()]
        man = P1.parent / f"P1_5080_MANIFEST_{st}.json"
        mstat = json.loads(man.read_text()).get("result", {}).get("status") if man.is_file() else None
        runs = {f"{arm}_s{sd}": ncomplete(RUNS, TAGS[sd], st, arm) for arm, sds in (("PO_LR", (1, 2, 3)), ("A0", (2, 3))) for sd in sds}
        dino = sum((DINO / st / f"{k}.npz").is_file() for k in keys)
        inv["streams"][st] = {"images_missing_domains": sorted(set(miss)), "p1_manifest": mstat, "runs_complete": runs, "dino_domains": dino}
        if mstat != "COMPLETE":
            todo["build_p1"].append(st)
        todo["runs"] += [(st, k, 15 - v) for k, v in runs.items() if v < 15]
        if dino < 15:
            todo["dino"].append((st, 15 - dino))
    zc = np.load(LISTS / "closed_imagenet_c.npz")
    ck = sorted({k.split("__")[0] for k in zc.files if k.endswith("__paths")})
    inv["closed"] = {"runs_complete": {f"{arm}_s{sd}": ncomplete(CLOSED_RUNS, TAGS[sd], "places365", arm) for arm in ("A0", "PO_LR") for sd in (1, 2, 3) if not (arm == "A0" and sd == 1)},
                     "p1_closed_domains": len(list((CLOSED_P1 / "places365" / "domains").glob("*"))) if (CLOSED_P1 / "places365" / "domains").is_dir() else 0,
                     "dino_domains": sum((DINO / "closed" / f"{k}.npz").is_file() for k in ck)}
    if inv["closed"]["dino_domains"] < 15:
        todo["dino"].append(("closed", 15 - inv["closed"]["dino_domains"]))
    import torch
    hub = Path(os.environ.get("ST_TORCH_HOME") or os.path.dirname(torch.hub.get_dir())) / "hub"
    inv["dino_hub_cache"] = all((hub / p).exists() for p in ("facebookresearch_dinov2_main", "checkpoints/dinov2_vitl14_pretrain.pth", "checkpoints/dinov2_vitl14_linear4_head.pth")) or \
        (REPO / "reproduction_setup/.runtime/torch-cache/hub/facebookresearch_dinov2_main").is_dir()
    data = Path(os.environ["VRDD_DATA_ROOT"])
    inv["laion_candidates"] = sorted(p.name for p in data.iterdir() if "laion" in p.name.lower()) if data.is_dir() else []
    # Table 3 closed-set datasets as read by imagenet/octta_data_closed.py (report only; their 5080 port is not done yet)
    inv["table3_datasets"] = {n: (data / p).is_dir() for n, p in (("IN-A", "ImageNet-A/imagenet-a"), ("IN-R", "ImageNet-R/imagenet-r"),
                                                                 ("IN-Sketch", "ImageNet-Sketch/sketch"))}
    inv["table2_laion_ood_dirs"] = sorted(p.name for p in data.iterdir() if p.name.upper().endswith(("-L", "_L")) or "LAION" in p.name.upper()) if data.is_dir() else []
    est = len(todo["build_p1"]) * 15 * SEC_P1_DOMAIN + sum(n for _, _, n in todo["runs"]) * SEC_DOMAIN + sum(n for _, n in todo["dino"]) * SEC_DINO_DOMAIN
    inv["todo"] = todo; inv["gpu_hours_estimate"] = round(est / 3600, 1)
    (REPO / "research_integration/port_5080/FK2D_INVENTORY.json").write_text(json.dumps(inv, indent=1))
    print(json.dumps(inv, indent=1))


if __name__ == "__main__":
    main()
