"""PART 18 (A18) efficiency of our systems: the PART 11 A3 cost harness (online/pace_online.py Online + install_wrappers,
unchanged and imported) on IN-C or LAION-C, Textures seed 1, domain 01 from the stored domain-00 boundary (symlinked, nothing
copied). Fresh process per measurement. NVML is sampled by the parent (baselines18/eff_launch.py).

Configs: pace_online.COST_CFG (A0, VIT_K2, A0_DINO, PACE) plus PO_LR_ALL_K2 = (PO_LR_ALL, K2 on, DINOv2 off), the second ViT-B
branch of TRIADE (TRIADE is COMPOSED from VIT_K2 + PO_LR_ALL_K2 + DINOv2 alone, see experiment_config.yaml A18).
Time = harness runtime_s of domain 01 (run_sm8.py:330 t_dom, before batch 0 is fetched -> after outputs.npz is written).
Torch peaks: the harness resets the peak right before its batch loop and Online resets it after each batch, so the
process peak over the domain is max over batches (incl. batch 0) of max_memory_allocated / reserved.
LAION: VRDD_P1_ROOT / VRDD_WORK_ROOT are set to the LAION roots and run_sm_laion_linux is imported first (sm_patch before
the harness module, as run_stream_laion.sh does).
  python -B -m research_integration.port_5080.baselines18.eff_ours --bench imagenet_c --cfg PACE --tag b18_eff_r1_PACE
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

T_PROC = time.perf_counter()
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

ap = argparse.ArgumentParser()
ap.add_argument("--bench", choices=["imagenet_c", "laion_c"], required=True)
ap.add_argument("--cfg", required=True)
ap.add_argument("--tag", required=True)
ap.add_argument("--a0-boundary-tag", default="b18_a0src", help="LAION: tag of the A0 domain-00 run")
a = ap.parse_args()

if a.bench == "laion_c":
    base = Path(os.environ["VRDD_5080_ROOT"])
    os.environ["VRDD_P1_ROOT"] = os.environ.get("VRDD_LAION_P1_ROOT", str(base / "LAION_P1" / "P1"))
    os.environ["VRDD_WORK_ROOT"] = os.environ.get("VRDD_LAION_WORK_ROOT", str(base / "work_laion"))
    from research_integration.port_5080 import run_sm_laion_linux  # noqa: F401,E402  (LAION order)

import numpy as np  # noqa: E402
import torch  # noqa: E402

from research_integration.port_5080.online import pace_online as PO  # noqa: E402

CFG = dict(PO.COST_CFG)
CFG["PO_LR_ALL_K2"] = ("PO_LR_ALL", True, False)
S = PO.S
BOUND = {"imagenet_c": {"PO_LR": "main", "PO_LR_ALL": "main", "A0": "p11_a0src"},
         "laion_c": {"PO_LR": "L_main", "PO_LR_ALL": "L_main", "A0": a.a0_boundary_tag}}


def link_boundary(arm):
    src = S.RUNS / BOUND[a.bench][arm] / PO.STREAM / arm / f"00_{S.G.DOMAINS[0]}"
    d = S.RUNS / a.tag / PO.STREAM / arm / f"00_{S.G.DOMAINS[0]}"
    if not (src / "COMPLETE.json").is_file():
        raise SystemExit(f"no domain-00 boundary at {src}")
    if not d.exists():
        d.mkdir(parents=True)
        for f in ("COMPLETE.json", "boundary_state.pt", "po_state.pt", "ema_state.pt"):
            if (src / f).exists():
                (d / f).symlink_to(src / f)
    return src


def main():
    arm, k2_on, dino_on = CFG[a.cfg]
    PO.RSL.install(PO.STREAM)
    src = link_boundary(arm)
    onl = PO.Online(k2_on, dino_on, False, None)
    t_load = time.perf_counter() - T_PROC
    PO.install_wrappers(onl)
    onl.timed = True
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize()
    S.run(arm, 1, None, a.tag, 1)
    out = S.RUNS / a.tag / PO.STREAM / arm / f"01_{S.G.DOMAINS[1]}"
    m = json.loads((out / "metrics.json").read_text())
    nb = len(onl.timing)
    n = int(sum(p[3] for p in onl.batch_peaks))
    res = {"bench": a.bench, "config": a.cfg, "arm": arm, "tag": a.tag, "k2": k2_on, "dino": dino_on,
           "domain": f"01_{S.G.DOMAINS[1]}", "boundary_from": str(src), "n_batches": nb, "n_images": n,
           "s_domain01": m["runtime_s"], "ms_img": 1000 * m["runtime_s"] / n,
           "gpu_compute_s": float(sum(t[0] for t in onl.timing)),
           "torch_alloc_peak_mib": max(p[0] for p in onl.batch_peaks) / 2**20,
           "torch_reserved_peak_mib": max(p[1] for p in onl.batch_peaks) / 2**20,
           "harness_peak_reserved_gib": m.get("peak_reserved_gib"),
           "model_load_s_before_harness": t_load, "proc_wall_s": time.perf_counter() - T_PROC,
           "acc": m.get("acc"), "auc": m.get("auc"), "h": m.get("h"), "device": torch.cuda.get_device_name(0)}
    (out / "eff18.json").write_text(json.dumps(res, indent=1))
    print("EFF18", json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
