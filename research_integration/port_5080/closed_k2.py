"""Table 3 (closed-set ImageNet-C) with the K2 rows. CPU only, read-only, run ON THE 5080 (outputs live there).
Paths and seeds exactly as closed_analyze.py (A0 seed 1 = closed P1 cache; seeds 2-3 = harness A0). K2 = the same causal
EMA(0.9) per-dim moment calibration to DOCO train_info as final_tables_k2.py (carried across the 15 domains), applied to
the logits of each arm; head W, b from strong_method/diag/head_vitb_augreg2_wb.npz (bitwise equal to the checkpoint head).
Reports ACC per arm and arm+K2, mean over domains, mean +- std over seeds, and paired PO_LR+K2 - A0 / - PO_LR.
  CUDA_VISIBLE_DEVICES= python -B -m research_integration.port_5080.closed_k2 > research_integration/port_5080/CLOSED_K2_REPORT.md
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from research_integration.port_5080 import closed_analyze as CA

REPO = Path(__file__).resolve().parents[2]
HW = np.load(REPO / "research_integration/strong_method/diag/head_vitb_augreg2_wb.npz")
W = HW["W"].astype(np.float64); B = HW["b"].astype(np.float64); PINV = np.linalg.pinv(W)
st = torch.load(REPO / "research_integration/port_5080/source_stats_3060.pt", map_location="cpu", weights_only=False)
SD_SRC = st["std"].double().numpy(); MU_SRC = st["mean"].double().numpy()
ARMS = ["A0", "A0_ALL", "PO_LR", "PO_LR_ALL"]


class K2:
    def __init__(s):
        s.mu = s.sd = None

    def __call__(s, L):
        f = (L.astype(np.float64) - B) @ PINV.T; out = np.empty_like(f)
        for i in range(0, len(f), 64):
            x = f[i:i + 64]; mu, sd = x.mean(0), x.std(0) + 1e-6
            s.mu = mu if s.mu is None else 0.9 * s.mu + 0.1 * mu
            s.sd = sd if s.sd is None else 0.9 * s.sd + 0.1 * sd
            out[i:i + 64] = (x - s.mu) / s.sd * SD_SRC + MU_SRC
        return out @ W.T + B


def path(arm, seed, k):
    if arm == "A0" and seed == 1:
        return CA.P1 / CA.ST / "domains" / k / "samples.npz"
    return CA.RUNS / CA.TAGS[seed] / CA.ST / arm / k / "outputs.npz"


def main():
    ds = CA.domains(); assert len(ds) == 15, ds
    res = {}
    for arm in ARMS:
        for sd in (1, 2, 3):
            k2 = K2(); a, ak = [], []
            for k in ds:
                p = path(arm, sd, k)
                if not p.is_file():
                    raise SystemExit(f"missing {p}")
                z = np.load(p); y = z["labels"]; kn = y >= 0; L = z["logits"]
                a.append(100 * float((L.argmax(1)[kn] == y[kn]).mean()))
                ak.append(100 * float((k2(L).argmax(1)[kn] == y[kn]).mean()))
            res[f"{arm}_s{sd}"] = a; res[f"{arm}+K2_s{sd}"] = ak
    ref = {sd: np.mean(res[f"A0_s{sd}"]) for sd in (1, 2, 3)}
    print("# Tabel 3: closed-set ImageNet-C (5080, seed 1-3, ACC %, 15 domain)\n")
    print("| Arm | ACC | +K2 | ΔK2 |\n|---|---|---|---|")
    for arm in ARMS:
        m = [np.mean(res[f"{arm}_s{s}"]) for s in (1, 2, 3)]; mk = [np.mean(res[f"{arm}+K2_s{s}"]) for s in (1, 2, 3)]
        print(f"| {arm} | {np.mean(m):.2f} ± {np.std(m, ddof=1):.2f} | {np.mean(mk):.2f} ± {np.std(mk, ddof=1):.2f} | {np.mean(mk) - np.mean(m):+.2f} |")
    for a, b in (("PO_LR+K2", "A0"), ("PO_LR+K2", "PO_LR"), ("A0+K2", "A0")):
        d = np.mean([np.array(res[f"{a}_s{s}"]) - np.array(res[f"{b}_s{s}"]) for s in (1, 2, 3)], 0)
        print(f"\n{a} − {b}: {d.mean():+.2f} pp, domain naik {int((d > 0).sum())}/15")
    print(f"\nParity: A0 mean ACC per seed {[round(v, 2) for v in ref.values()]} (CLOSED_REPORT: 65.00 mean over seeds)")
    (REPO / "research_integration/port_5080/CLOSED_K2_REPORT.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
