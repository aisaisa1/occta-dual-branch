"""Part 3 closed-set sample lists: IN-A, IN-R, IN-Sketch, IN-L (PART3_5080_PROMPT.md, Tahap 1). CPU only; no image opened.

Native closed-set paths (closed_imgnetCLASR.sh -> octta_closed_main.py -> octta_data_closed.load_closed_set_eval_loader):
- IN-A / IN-R: _build_original_index_imagefolder(<root>, expected 200 classes) (classes sorted by ImageNet index, files by
  sorted(os.listdir)); IN-Sketch: ImageNetSketchDataset (robustbench/data/sketchPath_no_labels_validated.txt, wnid in the
  class map, file present). Then _subset_dataset(NUM_EX 5000, np.random.RandomState(RNG_SEED 1).shuffle) and
  _build_loader(batch 64, shuffle=True, generator seed 1, drop_last=False): 78 x 64 + 1 x 8 = 5000 samples, 79 batches.
  One domain per dataset ("00_<dataset>"), model reset before it.
- IN-L: octta_data.load_imagenetl_with_ood (DATASET laion-c, ID_BENCHMARK laion_c, NUM_OOD_SAMPLES 0, NUM_EX 5000,
  severity 3, ORDER_1): Subset(CustomImageFolder(ImageNet-LAION-5K/<c>/intensity_level_3, imagenet_test_image_ids.txt),
  arange(5000)); octta_data._build_loader (batch 64, shuffle=True, seed 1, drop_last=True): 78 x 64 = 4992 per domain.
  Six continual domains, reset only before the first.

build : replicate the order with an index dataset through a real DataLoader iteration (same generator consumption as
        native: iterator base seed first, then the sampler permutation) and write
        p1_samples/closed_{imagenet_a,imagenet_r,imagenet_sketch,imagenet_l}.npz, keys "<NN_domain>__paths|__labels|__batch_idx"
        (+ "<NN_domain>__base_index": index into the native base dataset). Sample IDs are canonical Windows strings
        (IN-A/R/Sketch under D:\\datasets\\DOCO, IN-L under E:\\DOCO as the Part 2 LAION lists), opened via linux_paths.
verify: call the native loaders themselves (in-process, num_workers forced to 0, items replaced by their index, no
        transform) and compare order, paths, labels, sample and batch counts with the written files (Gate 1).
  python -B -m research_integration.port_5080.closed_lists_p3 build  --data-dir "$VRDD_DATA_ROOT"
  python -B -m research_integration.port_5080.closed_lists_p3 verify --data-dir "$VRDD_DATA_ROOT"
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
OUTDIR = Path(__file__).resolve().parent / "p1_samples"
D_PREFIX = "D:\\datasets\\DOCO"
L_PREFIX = "E:\\DOCO"
LAION_CORR = ["mosaic", "vertical_lines", "glitched", "luminance", "geometric_shapes", "sticker"]
NUM_EX, BATCH, SEED, LAION_SEV = 5000, 64, 1, 3
DATASETS = ("imagenet_a", "imagenet_r", "imagenet_sketch", "imagenet_l")
SINGLE = {"imagenet_a": ("ImageNet-A", "imagenet-a"), "imagenet_r": ("ImageNet-R", "imagenet-r"),
          "imagenet_sketch": ("ImageNet-Sketch", "sketch")}
EXPECT = {"imagenet_a": (5000, 79, False), "imagenet_r": (5000, 79, False), "imagenet_sketch": (5000, 79, False),
          "imagenet_l": (4992, 78, True)}  # (samples per domain, batches per domain, drop_last)


def out_path(ds):
    return OUTDIR / f"closed_{ds}.npz"


def c2i():
    return json.loads((IMNET / "robustbench/data/imagenet_class_to_id_map.json").read_text())


def base_single(ds, data_dir):
    """Base dataset (rel path, label) in the native order, built independently of the native code."""
    cmap = c2i()
    top, sub = SINGLE[ds]
    root = Path(data_dir) / top / sub
    if ds == "imagenet_sketch":
        out = []
        for line in (IMNET / "robustbench/data/sketchPath_no_labels_validated.txt").read_text(encoding="utf-8").splitlines():
            rel = line.strip()
            if rel and rel.split("/")[0] in cmap and (root / rel).is_file():
                out.append((rel, int(cmap[rel.split("/")[0]])))
        return root, out
    names = [e.name for e in os.scandir(root) if e.is_dir() and e.name in cmap]
    out = []
    for cls in sorted(names, key=cmap.get):
        for f in sorted(os.listdir(root / cls)):
            if (root / cls / f).is_file():
                out.append((f"{cls}/{f}", int(cmap[cls])))
    return root, out


def base_laion():
    cmap = c2i()
    ents = [ln.strip() for ln in (IMNET / "robustbench/data/imagenet_test_image_ids.txt").read_text().splitlines() if ln.strip()]
    return [(e, int(cmap[e.split("/")[0]])) for e in ents[:NUM_EX]]


def loader_order(n, drop_last):
    import torch
    from torch.utils.data import DataLoader

    class Idx(torch.utils.data.Dataset):
        def __len__(self):
            return n

        def __getitem__(self, i):
            return i

    g = torch.Generator()
    g.manual_seed(SEED)
    batches = [b.numpy() for b in DataLoader(Idx(), batch_size=BATCH, shuffle=True, num_workers=0, drop_last=drop_last,
                                             generator=g)]
    return np.concatenate(batches), np.concatenate([np.full(len(b), i, np.int32) for i, b in enumerate(batches)])


def canonical(ds, rel, corr=None):
    if ds == "imagenet_l":
        return f"{L_PREFIX}\\ImageNet-LAION-5K\\{corr}\\intensity_level_{LAION_SEV}\\{rel}"  # os.path.join as on the 3060 lists
    top, sub = SINGLE[ds]
    return D_PREFIX + "\\" + "\\".join([top, sub] + rel.split("/"))  # str(Path(root) / rel) on Windows


def domains(ds):
    return [f"{i:02d}_{c}" for i, c in enumerate(LAION_CORR)] if ds == "imagenet_l" else [f"00_{ds}"]


def build_one(ds, data_dir):
    import torch
    n_exp, nb_exp, drop = EXPECT[ds]
    if ds == "imagenet_l":
        base = base_laion()
        sub = np.arange(NUM_EX)
        root_info = "ImageNet-LAION-5K/<c>/intensity_level_3"
    else:
        root, base = base_single(ds, data_dir)
        idx = np.arange(len(base))
        np.random.RandomState(SEED).shuffle(idx)
        sub = idx[:NUM_EX] if len(base) > NUM_EX else np.arange(len(base))  # native: no Subset when len <= NUM_EX
        root_info = str(root)
    pos, bidx = loader_order(len(sub), drop)
    assert len(pos) == n_exp and int(bidx.max()) + 1 == nb_exp and len(set(pos.tolist())) == len(pos), (ds, len(pos))
    base_index = sub[pos]
    arrs, meta_dom = {}, {}
    for k in domains(ds):
        corr = k[3:] if ds == "imagenet_l" else None
        paths = [canonical(ds, base[j][0], corr) for j in base_index]
        arrs[f"{k}__paths"] = np.array(paths, dtype=np.str_)
        arrs[f"{k}__labels"] = np.array([base[j][1] for j in base_index], dtype=np.int64)
        arrs[f"{k}__batch_idx"] = bidx.astype(np.int32)
        arrs[f"{k}__base_index"] = base_index.astype(np.int64)
        meta_dom[k] = {"paths_sha256": hashlib.sha256("\n".join(paths).encode()).hexdigest(), "n": len(paths),
                       "batches": int(bidx.max()) + 1, "last_batch": int((bidx == bidx.max()).sum())}
    OUTDIR.mkdir(exist_ok=True)
    np.savez(out_path(ds), **arrs)
    meta = {"dataset": ds, "root": root_info, "base_len": len(base), "num_ex": NUM_EX, "drop_last": drop,
            "base_index_sha256": hashlib.sha256(base_index.astype(np.int64).tobytes()).hexdigest(),
            "classes_in_list": int(len({base[j][1] for j in base_index})), "torch": torch.__version__, "domains": meta_dom}
    out_path(ds).with_suffix(".json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return meta


def build(data_dir):
    res = {ds: build_one(ds, data_dir) for ds in DATASETS}
    print(json.dumps({ds: {k: m[k] for k in ("base_len", "classes_in_list", "drop_last")} |
                      {"n": [d["n"] for d in m["domains"].values()], "batches": [d["batches"] for d in m["domains"].values()],
                       "last_batch": [d["last_batch"] for d in m["domains"].values()]} for ds, m in res.items()}, indent=1))


def verify(data_dir):
    import torch
    sys.path.insert(0, str(IMNET))
    os.chdir(IMNET)  # robustbench list paths are relative to imagenet/
    import octta_data
    import octta_data_closed as ODC
    from robustbench import loaders as RL
    from torchvision.datasets import DatasetFolder

    RL.CustomDatasetFolder.__getitem__ = lambda self, index: (index, self.samples[index][1])
    DatasetFolder.__getitem__ = lambda self, index: (index, self.samples[index][1])
    ODC.ImageNetSketchDataset.__getitem__ = lambda self, index: (index, self.samples[index][1])
    octta_data._build_eval_transform = lambda cfg: None
    ODC._build_eval_transform = lambda cfg: None
    seen = {}

    def dl0_factory(real):
        def dl0(*a, **kw):
            kw["num_workers"] = 0
            kw.pop("worker_init_fn", None)
            seen["drop_last"] = kw.get("drop_last")
            return real(*a, **kw)
        return dl0
    octta_data.DataLoader = dl0_factory(octta_data.DataLoader)
    ODC.DataLoader = dl0_factory(ODC.DataLoader)
    res = {}
    for ds in DATASETS:
        z = np.load(out_path(ds), allow_pickle=False)
        n_exp, nb_exp, drop = EXPECT[ds]
        per = {}
        for k in domains(ds):
            name = {"imagenet_a": "imagenet-a", "imagenet_r": "imagenet-r", "imagenet_sketch": "imagenet-sketch",
                    "imagenet_l": "laion-c"}[ds]
            cfg = SimpleNamespace(DATA_DIR=str(data_dir), RNG_SEED=SEED, TEST=SimpleNamespace(BATCH_SIZE=BATCH),
                                  CORRUPTION=SimpleNamespace(DATASET=name, ID_BENCHMARK="laion_c" if ds == "imagenet_l" else "imagenet_c",
                                                             NUM_EX=NUM_EX, NUM_OOD_SAMPLES=0, OOD_DATASET="places365"))
            if ds == "imagenet_l":
                loader = ODC.load_closed_set_eval_loader(cfg, severity=LAION_SEV, corruption_type=k[3:])
            else:
                loader = ODC.load_closed_set_eval_loader(cfg)
            base_ds = loader.dataset.dataset  # Subset -> native base dataset
            batches = list(loader)
            idx = np.concatenate([b[0].numpy() for b in batches])
            lab = np.concatenate([b[1].numpy() for b in batches])
            native_paths = [str(base_ds.samples[int(i)][0]) for i in idx]
            mine = z[f"{k}__paths"].tolist()
            rel_mine = [p.replace("\\", "/") for p in mine]
            rel_ok = len(mine) == len(native_paths) and all(
                m.endswith(os.path.relpath(nv, data_dir).replace(os.sep, "/")) for m, nv in zip(rel_mine, native_paths))
            per[k] = {"native_order_equal": bool(np.array_equal(idx, z[f"{k}__base_index"])),
                      "paths_equal": bool(rel_ok), "labels_equal": bool(np.array_equal(lab, z[f"{k}__labels"])),
                      "n": int(len(idx)), "batches": len(batches), "last_batch": int(len(batches[-1][0])),
                      "drop_last": seen.get("drop_last"),
                      "counts_ok": len(idx) == n_exp and len(batches) == nb_exp and seen.get("drop_last") is drop
                      and bool(np.array_equal(np.concatenate([np.full(len(b[0]), i) for i, b in enumerate(batches)]),
                                              z[f"{k}__batch_idx"]))}
        res[ds] = per
    ok = all(all(v["native_order_equal"] and v["paths_equal"] and v["labels_equal"] and v["counts_ok"] for v in per.values())
             for per in res.values())
    out = {"torch": torch.__version__, "gate1_pass": ok, "result": res}
    (Path(__file__).resolve().parent / "logs" / "part3_gate1.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))
    if not ok:
        raise SystemExit("Gate 1 FAIL: native order/count differs from closed_<dataset>.npz")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "verify"])
    ap.add_argument("--data-dir", required=True)
    a = ap.parse_args()
    build(a.data_dir) if a.cmd == "build" else verify(a.data_dir)


if __name__ == "__main__":
    main()
