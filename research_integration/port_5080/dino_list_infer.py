"""Frozen DINOv2-L/14 lc logits on a P1-ordered sample list (5080, GPU, inference only, no labels in the model path).
Same model and transform as dual_backbone/stage0_infer.py (official dinov2_vitl14_lc, Resize 256 bicubic, CenterCrop 224,
ImageNet mean/std), but loaded from the LOCAL hub cache only (shared_trunk.prompt_dino.load_dinov2_lc_local: no download).
Output $DB0_OUT/dinov2_l14_lc/<name>/<NN_domain>.npz with logits (fp16) and labels, exactly the stage0 format, so existing
places365/ssb_hard files are reused. Gate: if a reference file for the same name/domain already exists from stage0, the
new argmax must agree >= 0.999 (checked on --check-domain, then the file is NOT overwritten).
  python -B -m research_integration.port_5080.dino_list_infer --list research_integration/port_5080/p1_samples/textures.npz --name textures
  python -B -m research_integration.port_5080.dino_list_infer --list research_integration/port_5080/p1_samples/closed_imagenet_c.npz --name closed
  python -B -m research_integration.port_5080.dino_list_infer --list research_integration/port_5080/p1_samples/laion_places365.npz
      --name laion_c/places365 --ref research_integration/port_5080/laion_ref/dino_places365_00_first256.npz
LAION lists carry the E:/DOCO (Windows) sample prefix (laion_linux.use_laion_prefix, detected from the first path). --ref = first 256
3060 logits of the first domain: gross-error gate argmax agreement >= 0.95 (frozen 2026-11-24 before any LAION DINO run;
not 0.999 because JPEG decoding differs between Windows and Linux, PROTOCOL_PARITY_5080 A2). The value is always printed.
Per-domain wall time and peak reserved VRAM are written to <out>/TIMING.json (efficiency table).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

from research_integration.port_5080 import linux_paths as LP  # noqa: E402
from research_integration.shared_trunk import prompt_dino as PD  # noqa: E402
from research_integration.shared_trunk.run_st import dino_transform  # noqa: E402


class DS(torch.utils.data.Dataset):
    def __init__(self, paths, tf):
        self.paths, self.tf = paths, tf

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with Image.open(LP.to_linux(self.paths[i])) as im:
            return self.tf(im.convert("RGB"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", required=True); ap.add_argument("--name", required=True); ap.add_argument("--ref")
    a = ap.parse_args()
    out = Path(os.environ.get("DB0_OUT", "/media/aisya/Data/DOCO_5080/DB0")) / "dinov2_l14_lc" / a.name
    out.mkdir(parents=True, exist_ok=True)
    z = np.load(a.list, allow_pickle=False)
    doms = sorted({k.split("__")[0] for k in z.files if "__paths" in k})
    from research_integration.port_5080 import laion_linux as LL
    if str(z[f"{doms[0]}__paths"][0]).startswith(LL.LAION_PREFIX):
        LL.use_laion_prefix()
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    m = PD.load_dinov2_lc_local().cuda().eval()
    tf = dino_transform(); t0 = time.perf_counter()
    ref = next((k for k in doms if (out / f"{k}.npz").is_file()), None)
    if ref is not None:  # parity with the existing stage0 file on its first 256 samples
        paths = z[f"{ref}__paths"].tolist()[:256]
        with torch.no_grad():
            x = torch.stack([DS(paths, tf)[i] for i in range(len(paths))]).cuda()
            new = m(x).float().cpu().numpy()
        old = np.load(out / f"{ref}.npz")["logits"][:256].astype(np.float32)
        agree = float((new.argmax(1) == old.argmax(1)).mean())
        print(f"parity {a.name}/{ref}: argmax agreement {agree:.4f}, max |dlogit| {np.abs(new - old).max():.3f}", flush=True)
        if agree < 0.999:
            raise SystemExit("BLOCKED: DINO parity with the existing stage0 logits < 0.999")
    if a.ref:  # cross-machine gate vs 3060 logits (first domain, first 256 samples)
        r = np.load(a.ref)
        paths = z[f"{doms[0]}__paths"].tolist()[:len(r["labels"])]
        if not np.array_equal(z[f"{doms[0]}__labels"][:len(paths)], r["labels"]):
            raise SystemExit("BLOCKED: --ref labels differ from the list")
        with torch.no_grad():
            x = torch.stack([DS(paths, tf)[i] for i in range(len(paths))]).cuda()
            new = m(x).float().cpu().numpy()
        old = r["logits"].astype(np.float32)
        agree = float((new.argmax(1) == old.argmax(1)).mean())
        print(f"cross-machine parity {a.name}/{doms[0]} vs 3060: argmax agreement {agree:.4f}, max |dlogit| {np.abs(new - old).max():.3f}", flush=True)
        if agree < 0.95:
            raise SystemExit("BLOCKED: DINO cross-machine parity with the 3060 logits < 0.95")
    tfile = out / "TIMING.json"
    timing = json.loads(tfile.read_text()) if tfile.is_file() else {}
    for k in doms:
        f = out / f"{k}.npz"
        if f.is_file():
            print(f"{a.name} {k} exists, skipped", flush=True); continue
        paths = z[f"{k}__paths"].tolist()
        dl = torch.utils.data.DataLoader(DS(paths, tf), batch_size=128, shuffle=False, num_workers=8)
        L = []
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); td = time.perf_counter()
        with torch.no_grad():
            for x in dl:
                L.append(m(x.cuda(non_blocking=True)).float().cpu().numpy().astype(np.float16))
        torch.cuda.synchronize()
        np.savez(f, logits=np.concatenate(L), labels=z[f"{k}__labels"])
        timing[k] = {"wall_s": time.perf_counter() - td, "n": len(paths), "batch": 128, "workers": 8,
                     "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30, "device": torch.cuda.get_device_name(0)}
        tfile.write_text(json.dumps(timing, indent=1))
        print(f"{a.name} {k} done {time.perf_counter() - t0:7.1f}s", flush=True)


if __name__ == "__main__":
    main()
