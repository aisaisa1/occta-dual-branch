"""Closed-set CTTA sample lists for ImageNet-C (PROTOCOL_CLOSED.md). CPU only; no image is opened.

Native closed-set path (closed_imgnetCLASR.sh -> octta_closed_main.py -> octta_data_closed.load_closed_set_eval_loader ->
octta_data.load_imagenetc_with_ood with CORRUPTION.NUM_OOD_SAMPLES 0): ID = Subset(CustomImageFolder(<ImageNet-C>/<c>/5,
robustbench imagenet_test_image_ids.txt), arange(NUM_EX=5000)); DataLoader(batch 64, shuffle=True, drop_last=True,
generator seeded RNG_SEED, num_workers=4). A fresh loader per corruption, so every domain has the same index permutation;
78 batches x 64 = 4992 samples per domain (8 dropped).

build : replicate that order with an index dataset through a real DataLoader iteration (same RNG consumption as native:
        the iterator base seed is drawn from the generator before the sampler permutation) and write
        p1_samples/closed_imagenet_c.npz with keys "<NN_corruption>__paths|__labels|__batch_idx" (canonical 3060 strings).
verify: call the native octta_data loader itself (in-process, num_workers forced to 0, items replaced by their index) and
        compare the order with the written file. Requires the ImageNet-C directory only for the root path string.
  python -B -m research_integration.port_5080.closed_lists build
  python -B -m research_integration.port_5080.closed_lists verify --data-dir <dir containing ImageNet-C>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

REPO = Path(__file__).resolve().parents[2]
IMNET = REPO / "imagenet"
OUT = Path(__file__).resolve().parent / "p1_samples" / "closed_imagenet_c.npz"
CANONICAL_PREFIX = "D:\\datasets\\DOCO"
CORR = ["gaussian_noise", "shot_noise", "impulse_noise", "defocus_blur", "glass_blur", "motion_blur", "zoom_blur", "snow",
        "frost", "fog", "brightness", "contrast", "elastic_transform", "pixelate", "jpeg_compression"]
NUM_EX, BATCH, SEED, SEVERITY = 5000, 64, 1, 5


def id_list():
    lines = (IMNET / "robustbench/data/imagenet_test_image_ids.txt").read_text().splitlines()
    c2i = json.loads((IMNET / "robustbench/data/imagenet_class_to_id_map.json").read_text())
    ents = [ln.strip() for ln in lines if ln.strip()]
    return [(e, int(c2i[e.split("/")[0]])) for e in ents]


def replicated_order():
    import torch
    from torch.utils.data import DataLoader

    class Idx(torch.utils.data.Dataset):
        def __len__(self):
            return NUM_EX

        def __getitem__(self, i):
            return i

    g = torch.Generator()
    g.manual_seed(SEED)
    dl = DataLoader(Idx(), batch_size=BATCH, shuffle=True, num_workers=0, drop_last=True, generator=g)
    return np.concatenate([b.numpy() for b in dl])


def build():
    ents = id_list()[:NUM_EX]
    order = replicated_order()
    assert len(order) == 78 * BATCH and len(set(order.tolist())) == len(order)
    arrs, man = {}, {}
    for i, c in enumerate(CORR):
        k = f"{i:02d}_{c}"
        root = f"{CANONICAL_PREFIX}\\ImageNet-C\\{c}\\{SEVERITY}"
        paths = [root + "\\" + ents[j][0] for j in order]           # os.path.join(root, entry) as on the 3060
        arrs[f"{k}__paths"] = np.array(paths, dtype=np.str_)
        arrs[f"{k}__labels"] = np.array([ents[j][1] for j in order], dtype=np.int64)
        arrs[f"{k}__batch_idx"] = np.repeat(np.arange(78), BATCH).astype(np.int32)
        man[k] = hashlib.sha256("\n".join(paths).encode()).hexdigest()
    OUT.parent.mkdir(exist_ok=True)
    np.savez(OUT, order=order, **arrs)
    import torch
    meta = {"order_sha256": hashlib.sha256(order.astype(np.int64).tobytes()).hexdigest(), "torch": torch.__version__,
            "n_per_domain": int(len(order)), "classes_in_domain": int(len({ents[j][1] for j in order})), "paths_sha256": man}
    (OUT.with_suffix(".json")).write_text(json.dumps(meta, indent=1))
    print(json.dumps({k: meta[k] for k in ("order_sha256", "torch", "n_per_domain", "classes_in_domain")}))


def verify(data_dir):
    import torch
    sys.path.insert(0, str(IMNET))
    os.chdir(IMNET)                                   # robustbench list paths are relative to imagenet/
    import octta_data
    from robustbench import loaders as RL

    RL.CustomDatasetFolder.__getitem__ = lambda self, index: (index, self.samples[index][1])
    octta_data._build_eval_transform = lambda cfg: None
    real_dl = octta_data.DataLoader

    def dl0(*a, **kw):
        kw["num_workers"] = 0
        kw.pop("worker_init_fn", None)
        return real_dl(*a, **kw)
    octta_data.DataLoader = dl0
    cfg = SimpleNamespace(DATA_DIR=str(data_dir), RNG_SEED=SEED, TEST=SimpleNamespace(BATCH_SIZE=BATCH),
                          CORRUPTION=SimpleNamespace(ID_BENCHMARK="imagenet_c", NUM_EX=NUM_EX, NUM_OOD_SAMPLES=0,
                                                     OOD_DATASET="places365"))
    z = np.load(OUT)
    res = {}
    for c in (CORR[0], CORR[-1]):
        loader = octta_data.load_imagenetc_with_ood(cfg, SEVERITY, c)
        idx = np.concatenate([b[0].numpy() for b in loader])
        res[c] = bool(np.array_equal(idx, z["order"]))
    print(json.dumps({"torch": torch.__version__, "native_order_equal": res}))
    if not all(res.values()):
        raise SystemExit("native order differs from closed_imagenet_c.npz")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "verify"])
    ap.add_argument("--data-dir")
    a = ap.parse_args()
    build() if a.cmd == "build" else verify(a.data_dir)


if __name__ == "__main__":
    main()
