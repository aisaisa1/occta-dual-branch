"""PART 18 (A18) two-encoder breakdown: frozen DINOv2-L/14 lc inference alone on the efficiency workload (Textures seed 1,
P1 sample order), batch 64, same loading and forward code as PACE (online/pace_online.py Online.load_dino_batch and the
DINOv2 part of after_forward: PIL + dino_transform, tf32 off, fp32 logits copied to CPU). Domain 00 = warm-up (untimed),
domain 01 timed from right before the first batch is loaded to after the last logits are on the CPU. NVML is sampled by the
parent (baselines18/eff_launch.py).
  python -B -m research_integration.port_5080.baselines18.dino_alone --bench imagenet_c --out <dir>
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

T_PROC = time.perf_counter()
REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
ap = argparse.ArgumentParser()
ap.add_argument("--bench", choices=["imagenet_c", "laion_c"], required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
if a.bench == "laion_c":
    base = Path(os.environ["VRDD_5080_ROOT"])
    os.environ["VRDD_P1_ROOT"] = os.environ.get("VRDD_LAION_P1_ROOT", str(base / "LAION_P1" / "P1"))
    os.environ["VRDD_WORK_ROOT"] = os.environ.get("VRDD_LAION_WORK_ROOT", str(base / "work_laion"))
    from research_integration.port_5080 import run_sm_laion_linux  # noqa: F401,E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

from research_integration.port_5080.online import pace_online as PO  # noqa: E402


def run_domain(onl, index):
    S = PO.S
    with np.load(S.P1 / "domains" / f"{index:02d}_{S.G.DOMAINS[index]}" / "samples.npz", allow_pickle=False) as z:
        paths = [str(p) for p in z["paths"]]
    nb = len(paths) // 64
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for b in range(nb):
        onl.load_dino_batch(paths[b * 64:(b + 1) * 64])
        tf_m, tf_c = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
        with torch.no_grad():
            Ld32 = onl.dino(onl.xd.cuda(non_blocking=True)).float().cpu().numpy()
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = tf_m, tf_c
        assert np.isfinite(Ld32).all()
    torch.cuda.synchronize()
    return time.perf_counter() - t0, nb * 64, f"{index:02d}_{S.G.DOMAINS[index]}"


def main():
    PO.RSL.install(PO.STREAM)
    onl = PO.Online(False, True, False, None)
    torch.cuda.reset_peak_memory_stats()
    run_domain(onl, 0)
    s, n, dom = run_domain(onl, 1)
    res = {"bench": a.bench, "config": "DINO_ALONE", "domain": dom, "n_images": n, "s_domain01": s, "ms_img": 1000 * s / n,
           "torch_alloc_peak_mib": torch.cuda.max_memory_allocated() / 2**20,
           "torch_reserved_peak_mib": torch.cuda.max_memory_reserved() / 2**20,
           "proc_wall_s": time.perf_counter() - T_PROC, "device": torch.cuda.get_device_name(0)}
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out / "eff18.json").write_text(json.dumps(res, indent=1))
    print("EFF18", json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
