"""E5A sample lists (unknown ratio r = 0.10, 0.25; IN-C, seed 1, 6 OOD streams x 15 domains), native definition
(frozen_config.yaml E5: NUM_ID 5000, NUM_OOD = int(r 5000 / (1 - r)) = 555 / 1666).

Native mixture (imagenet/octta_data._load_with_ood, unchanged): ID = first NUM_EX=5000 images of the sorted ImageNet-C
folder; OOD = indices[:NUM_OOD] of np.random.RandomState(RNG_SEED=1).shuffle(arange(n_ood_folder)); loader = shuffle with
torch.Generator(seed 1), batch 64, drop_last. Therefore the r < 0.5 OOD set is a prefix (in subset order) of the r = 0.5 set.
No new file is read for the lists themselves: every sample is mapped through the recorded r = 0.5 lists (p1_samples) and the
read-only dataset folders are only listed (os.scandir, no copy, no download).

Gates (all must hold, else the stream is BLOCKED):
  G1 the loader order for N = 10000 reproduces the recorded known/unknown layout of all 9984 positions;
  G2 the sorted ImageNet-C ID listing reproduces every recorded ID path at its combined index (and gives the 16 dropped ones);
  G3 the native OOD listing (OODImageFolder / RecursiveImageFolderOOD order) permuted by RandomState(1) reproduces every
     recorded OOD path at its subset position; if it does not for a domain, positions needed by r and dropped from the record
     cannot be recovered -> that domain (and the stream) is BLOCKED;
  G4 every new path exists.
Output: $VRDD_5080_ROOT/PACE_FINAL_EXPERIMENTS/05_unknown_ratio/lists/r{010,025}/<stream>.npz (p1_samples layout:
<NN_c>__paths/__labels/__batch_idx) + LISTS_MANIFEST.json.
  python -B -m research_integration.port_5080.pace_final.e5_lists
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from research_integration.port_5080 import linux_paths as LP

ST = ["places365", "textures", "inaturalist", "sun", "ssb_hard", "ninco"]
CORR = ["gaussian_noise", "shot_noise", "impulse_noise", "defocus_blur", "glass_blur", "motion_blur", "zoom_blur", "snow",
        "frost", "fog", "brightness", "contrast", "elastic_transform", "pixelate", "jpeg_compression"]
RATIOS = {"r010": 0.10, "r025": 0.25}
NUM_ID = 5000
OODCFG = {"places365": ("flat", "PLACES365-C", "val_256"), "inaturalist": ("flat", "iNaturalist-C", "images"),
          "sun": ("flat", "SUN-C", "images"), "textures": ("folder", "Textures-C", "images"),
          "ninco": ("folder", "NINCO_OOD_classes-C", "images"), "ssb_hard": ("folder", "SSB-Hard-C", "images")}
IMG_FLAT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
IMG_FOLDER = {".jpg", ".jpeg", ".png", ".ppm", ".bmp", ".pgm", ".tif", ".tiff", ".webp"}
EXP = Path(os.environ["VRDD_5080_ROOT"]) / "PACE_FINAL_EXPERIMENTS/05_unknown_ratio/lists"


class _Idx(Dataset):
    def __init__(self, n):
        self.n = n

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        return i


def loader_order(n):
    """Combined-dataset index per output position (native _build_loader: shuffle, batch 64, drop_last, Generator seed 1)."""
    g = torch.Generator(); g.manual_seed(1)
    return torch.cat(list(DataLoader(_Idx(n), batch_size=64, shuffle=True, drop_last=True, num_workers=0, generator=g))).numpy()


RB = Path(__file__).resolve().parents[3] / "imagenet/robustbench/data"


def id_listing(c):
    """robustbench CustomImageFolder (imagenet/robustbench/loaders.make_custom_dataset): fixed id list + class map."""
    root = LP.DATA_ROOT / "ImageNet-C" / c / "5"
    cmap = json.loads((RB / "imagenet_class_to_id_map.json").read_text())
    return [(root / ln.strip(), cmap[ln.split("/")[0]]) for ln in (RB / "imagenet_test_image_ids.txt").read_text().splitlines() if ln.strip()]


def _win_key(p, root):
    """NTFS directory enumeration order (upcased name; flat folders)."""
    return tuple(x.upper() for x in p.relative_to(root).parts)


def _winpath_key(p, root):
    """sorted(WindowsPath) on the 3060: PureWindowsPath compares parts lower-cased (str.lower)."""
    return tuple(x.lower() for x in p.relative_to(root).parts)


def ood_listing(st, c):
    """Native OOD order as on the 3060 (Windows, NTFS): flat = directory enumeration (NTFS collation, upcased name),
    folder = sorted(WindowsPath) (case-insensitive parts). PLACES365-C/gaussian_noise/5 on the 3060 also held the 64
    smoke_*.JPEG files (DOCO_PROTOCOL_AUDIT C2; linux_paths.SMOKE_DIR), included at their collated position."""
    typ, comp, sub = OODCFG[st]
    root = LP.DATA_ROOT / comp / c / "5" / sub
    if typ == "flat":
        fs = [p for p in root.glob("*") if p.suffix.lower() in IMG_FLAT]
        if st == "places365" and c == "gaussian_noise":
            fs += [root / p.name for p in LP.SMOKE_DIR.glob("smoke_*") if p.suffix.lower() in IMG_FLAT]
        return sorted(fs, key=lambda p: _win_key(p, root))
    return sorted((p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMG_FOLDER), key=lambda p: _winpath_key(p, root))


def canon_like(q, lp, n):
    """Canonical (3060) string for linux path lp, in the separator style of the recorded sibling q (same root, n tail parts)."""
    s = str(q); pos = len(s)
    for _ in range(n):
        pos = max(s.rfind("/", 0, pos), s.rfind("\\", 0, pos))
    tail = s[pos + 1:]
    sep = "/" if "/" in tail else "\\"
    return s[:pos] + s[pos] + sep.join(lp.parts[-n:])


def main():
    o10k = loader_order(10000)
    man = {"definition": "native octta_data mixture, NUM_ID 5000, NUM_OOD int(r 5000/(1-r)), RNG_SEED 1, batch 64, drop_last",
           "ratios": {}, "streams": {}}
    orders = {k: loader_order(NUM_ID + int(r * NUM_ID / (1 - r))) for k, r in RATIOS.items()}
    for k, r in RATIOS.items():
        n_ood = int(r * NUM_ID / (1 - r)); o = orders[k]
        man["ratios"][k] = {"r": r, "num_ood": n_ood, "n_total": NUM_ID + n_ood, "n_kept": int(len(o)), "batches": int(len(o) // 64),
                            "known_kept": int((o < NUM_ID).sum()), "unknown_kept": int((o >= NUM_ID).sum()),
                            "actual_unknown_fraction": float((o >= NUM_ID).mean())}
    for st in ST:
        z = np.load(LP.HERE / "p1_samples" / f"{st}.npz", allow_pickle=False)
        out = {k: {} for k in RATIOS}
        rep = {"blocked": None, "domains": {}}
        for i, c in enumerate(CORR):
            key = f"{i:02d}_{c}"
            p, lab = z[f"{key}__paths"], z[f"{key}__labels"]
            d = {"G1": bool(np.array_equal(lab >= 0, o10k < NUM_ID))}
            idl = id_listing(c)
            idrec = {int(j): (str(pp), int(ll)) for j, pp, ll in zip(o10k, p, lab) if j < NUM_ID}
            d["G2"] = all(LP.to_linux(v[0]) == idl[j][0] and v[1] == idl[j][1] for j, v in idrec.items())
            _smk = lambda x: LP.to_linux(x) if not Path(str(x).replace("\\", "/")).name.startswith("smoke_") else None  # noqa: E731
            oodl = ood_listing(st, c)
            perm = np.arange(len(oodl)); np.random.RandomState(1).shuffle(perm)
            oodrec = {int(j) - NUM_ID: str(pp) for j, pp in zip(o10k, p) if j >= NUM_ID}
            g3 = all((LP.to_linux(v) == oodl[perm[t]]) if _smk(v) is not None else oodl[perm[t]].name == Path(str(v).replace("\\", "/")).name
                     for t, v in oodrec.items())
            d["G3"] = g3; d["n_ood_folder"] = len(oodl)
            qid, qood = next(iter(idrec.values()))[0], next(iter(oodrec.values()))
            rel_ood = len(LP.to_linux(qood).relative_to(LP.DATA_ROOT / OODCFG[st][1] / c / "5" / OODCFG[st][2]).parts)
            for k, r in RATIOS.items():
                n_ood = int(r * NUM_ID / (1 - r)); o = orders[k]
                paths, labels, miss = [], [], 0
                for j in o:
                    j = int(j)
                    if j < NUM_ID:
                        paths.append(idrec[j][0] if j in idrec else canon_like(qid, idl[j][0], 2)); labels.append(idl[j][1])
                    else:
                        t = j - NUM_ID
                        if t in oodrec:
                            paths.append(oodrec[t])
                        elif g3:
                            paths.append(canon_like(qood, oodl[perm[t]], rel_ood)); miss += 1
                        else:
                            paths.append(None); miss += 1
                        labels.append(-1)
                ok_paths = all(x is not None for x in paths)
                g4 = ok_paths and all(LP.to_linux(x).is_file() for x in paths)
                d[f"{k}_filled_from_listing"] = miss; d[f"{k}_G4"] = g4
                if not (d["G1"] and d["G2"] and g4):
                    rep["blocked"] = rep["blocked"] or f"{key} {k}: G1 {d['G1']} G2 {d['G2']} G3 {g3} G4 {g4}"
                else:
                    out[k][key] = (np.array(paths), np.array(labels, dtype=np.int64))
            rep["domains"][key] = d
            print(st, key, json.dumps(d), flush=True)
        man["streams"][st] = rep
        if rep["blocked"] is None:
            for k in RATIOS:
                (EXP / k).mkdir(parents=True, exist_ok=True)
                arr = {}
                for key, (pp, ll) in out[k].items():
                    arr[f"{key}__paths"], arr[f"{key}__labels"] = pp, ll
                    arr[f"{key}__batch_idx"] = np.repeat(np.arange(len(ll) // 64), 64)
                np.savez(EXP / k / f"{st}.npz", **arr)
                rep[f"{k}_sha256"] = LP.sha256(EXP / k / f"{st}.npz")
    EXP.mkdir(parents=True, exist_ok=True)
    (EXP / "LISTS_MANIFEST.json").write_text(json.dumps(man, indent=1), encoding="utf-8")
    print(json.dumps({"ratios": man["ratios"], "blocked": {s: v["blocked"] for s, v in man["streams"].items()}}))


if __name__ == "__main__":
    main()
