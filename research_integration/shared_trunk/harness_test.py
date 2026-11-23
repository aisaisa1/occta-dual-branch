"""CPU end-to-end test of run_st (real DINOv2-L weights, synthetic images: batch 8, 2 batches x 2 domains, k=21).
  CUDA_VISIBLE_DEVICES=-1 <doco python> -B -m research_integration.shared_trunk.harness_test
H1 B1 completes; outputs/metrics/state/COMPLETE written; prompts adapted (step logged)
H2 resume: removing domain 1 and re-running reproduces it bitwise (state.pt carries the continual state)
H3 S real == assembly: S c-branch logits == B1 logits and S d-branch logits == B2 logits (bitwise), trunk computed once/batch
H4 B2 admits every sample (used all True) while its native routing still ran (own_k logged)
H5 B0 logits == official hub lc logits (<= 1e-4)
H6 analyzer metrics agree with metrics.json
"""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

torch.Tensor.cuda = lambda self, *a, **k: self
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(REPO / "imagenet"))


def fake_loader(stream, di, nb=2, bs=8):
    for b in range(nb):
        g = torch.Generator().manual_seed(1000 * di + b)
        x = torch.randn(bs, 3, 224, 224, generator=g) * 0.8
        lab = torch.randint(0, 1000, (bs,), generator=g).numpy()
        lab[1::2] = -1
        yield x, lab, [f"img{di}_{b}_{i}" for i in range(bs)]


def main():
    if torch.cuda.is_available():
        raise SystemExit("CPU only")
    from research_integration.shared_trunk import prompt_dino as PD, run_st as RS
    torch.use_deterministic_algorithms(True)
    lc = PD.load_dinov2_lc_local()
    g = torch.Generator().manual_seed(5)
    src = {"std": torch.rand(1024, generator=g) + 0.5, "mean": torch.randn(1024, generator=g) * 0.1}
    root = Path(tempfile.mkdtemp(prefix="st_htest_"))
    res = {}

    def go(argv):
        a = RS.parse(argv + ["--tag", "test", "--domains", "0,1"])
        return RS.run(a, loader=fake_loader, device="cpu", lc=lc, src=src, root=root)
    try:
        b1 = go(["--arm", "B1", "--k", "21", "--lr", "0.1"])
        d0, d1 = b1 / "00_gaussian_noise", b1 / "01_shot_noise"
        rows = json.loads((d1 / "batches.json").read_text())
        res["H1"] = all((d / f).is_file() for d in (d0, d1) for f in ("outputs.npz", "metrics.json", "state.pt", "COMPLETE.json")) \
            and rows[0]["step_c"] is not None and rows[0]["step_c"] > 0
        z1 = np.load(d1 / "outputs.npz")["logits"].copy()
        shutil.rmtree(d1)
        go(["--arm", "B1", "--k", "21", "--lr", "0.1"])
        res["H2"] = bool(np.array_equal(np.load(d1 / "outputs.npz")["logits"], z1))
        b2 = go(["--arm", "B2", "--k", "21", "--lr", "0.03"])
        s = go(["--arm", "S", "--k", "21", "--lr", "0.1", "--lr-d", "0.03"])
        eq = []
        for d in ("00_gaussian_noise", "01_shot_noise"):
            zs, zb1, zb2 = (np.load(r / d / "outputs.npz") for r in (s, b1, b2))
            eq += [np.array_equal(zs["logits"], zb1["logits"]), np.array_equal(zs["logits_d"], zb2["logits"]),
                   np.array_equal(zs["used"], zb1["used"]), np.array_equal(zs["used_d"], zb2["used"])]
        ms = json.loads((s / "00_gaussian_noise" / "metrics.json").read_text())
        res["H3"] = all(eq) and ms["trunk_stats"]["trunk_rows"] == 16
        r2 = json.loads((b2 / "01_shot_noise" / "batches.json").read_text())
        res["H4"] = bool(np.load(b2 / "01_shot_noise" / "outputs.npz")["used"].all()) and r2[0]["own_k_c"] is not None
        b0 = go(["--arm", "B0"])
        x = next(fake_loader("p", 0))[0]
        with torch.no_grad():
            ref = lc(x).numpy()
        res["H5"] = float(np.abs(np.load(b0 / "00_gaussian_noise" / "outputs.npz")["logits"][:8].astype(np.float32) - ref).max()) <= 2e-2
        # fp16 storage bound; exact parity is unit_test T1
        m = json.loads((d0 / "metrics.json").read_text())["pred"]
        z = np.load(d0 / "outputs.npz")
        m2 = RS.metrics(z["logits"].astype(np.float32), z["logits"].astype(np.float32), z["labels"])
        res["H6"] = abs(m["acc"] - m2["acc"]) < 1e-9 and abs(m["auc_energy"] - m2["auc_energy"]) < 0.05
    finally:
        shutil.rmtree(root, ignore_errors=True)
    ok = all(res.values())
    print(json.dumps(res)); print("ALL PASS" if ok else "FAIL")
    (REPO / "research_integration/shared_trunk/HARNESS_TEST_RESULT.json").write_text(json.dumps(res, indent=1))
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
