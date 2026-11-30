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
RATIOS = {"r010": 0.10, "r025": 0.25, "r075": 0.75, "r090": 0.90}
NUM_ID = 5000  # r = 0.50 (and r <= 0.5) ID count
UNK_GT = 5000  # rule_gt_0_5: unknown = min(5000, available unique)


def sizes(r, n_ood_folder=None):
    """(num_id, num_ood) per ratio. r <= 0.5: native (NUM_ID 5000, NUM_OOD int(r 5000/(1-r))); r > 0.5: frozen E5.rule_gt_0_5
    (unknown = min(5000, available unique), known = int(unknown (1-r)/r), no replacement; amendment A7)."""
    if r <= 0.5:
        return NUM_ID, int(r * NUM_ID / (1 - r))
    u = UNK_GT if n_ood_folder is None else min(UNK_GT, n_ood_folder)
    return int(u * (1 - r) / r), u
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


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--ratios", nargs="+", default=["r010", "r025"], choices=sorted(RATIOS))
    ap.add_argument("--streams", nargs="+", default=ST, choices=ST)
    a = ap.parse_args(argv)
    ratios = {k: RATIOS[k] for k in a.ratios}
    o10k = loader_order(10000)
    mpath = EXP / "LISTS_MANIFEST.json"
    man = json.loads(mpath.read_text()) if mpath.is_file() else {"ratios": {}, "streams": {}}
    man["definition"] = ("native octta_data mixture, RNG_SEED 1, batch 64, drop_last; r <= 0.5: NUM_ID 5000, NUM_OOD int(r 5000/(1-r)); "
                         "r > 0.5 (amendment A7, E5.rule_gt_0_5): NUM_OOD min(5000, available), NUM_ID int(NUM_OOD (1-r)/r), "
                         "non-native (known reduced, unknown fixed 5000)")
    orders = {}

    def order(n):
        if n not in orders:
            orders[n] = loader_order(n)
        return orders[n]
    for k, r in ratios.items():
        n_id, n_ood = sizes(r); o = order(n_id + n_ood)
        man["ratios"][k] = {"r": r, "num_id": n_id, "num_ood": n_ood, "n_total": n_id + n_ood, "n_kept": int(len(o)),
                            "batches": int(len(o) // 64), "known_kept": int((o < n_id).sum()), "unknown_kept": int((o >= n_id).sum()),
                            "actual_unknown_fraction": float((o >= n_id).mean()),
                            "label": "native" if r <= 0.5 else "non-native (known reduced, unknown fixed 5000)"}
    for st in a.streams:
        z = np.load(LP.HERE / "p1_samples" / f"{st}.npz", allow_pickle=False)
        out = {k: {} for k in ratios}
        rep = man["streams"].get(st, {"blocked": None, "domains": {}})
        rep.update({f"{k}_blocked": None for k in ratios})
        for i, c in enumerate(CORR):
            key = f"{i:02d}_{c}"
            p, lab = z[f"{key}__paths"], z[f"{key}__labels"]
            d = rep["domains"].get(key, {})
            d["G1"] = bool(np.array_equal(lab >= 0, o10k < NUM_ID))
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
            for k, r in ratios.items():
                n_id, n_ood = sizes(r, len(oodl) if r > 0.5 else None); o = order(n_id + n_ood)
                if r <= 0.5:
                    n_ood = min(n_ood, len(oodl))  # native: takes all when the folder is not larger
                paths, labels, miss = [], [], 0
                for j in o:
                    j = int(j)
                    if j < n_id:
                        paths.append(idrec[j][0] if j in idrec else canon_like(qid, idl[j][0], 2)); labels.append(idl[j][1])
                    else:
                        t = j - n_id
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
                ok = d["G1"] and d["G2"] and g4
                if r > 0.5:
                    # G5: ID = prefix of the r 0.50 ID list, OOD set (before drop_last) == the r 0.50 OOD set
                    nl = lambda x: str(LP.to_linux(x))  # noqa: E731
                    id05 = {nl(v[0]) for v in idrec.values()} | {str(idl[j][0]) for j in range(NUM_ID)}
                    ood05 = {str(oodl[perm[t]]) for t in range(min(UNK_GT, len(oodl)))}
                    ood_new = {str(oodl[perm[t]]) for t in range(n_ood)}
                    kept_id = [nl(x) for x, y in zip(paths, labels) if y >= 0] if ok_paths else []
                    kept_ood = [x for x, y in zip(paths, labels) if y < 0] if ok_paths else []
                    g5 = (ok_paths and n_id <= NUM_ID and all(x in id05 for x in kept_id) and ood_new == ood05
                          and all((_smk(x) is None) or nl(x) in ood_new for x in kept_ood)
                          and all((_smk(v) is None) or nl(v) in ood_new for v in oodrec.values()))
                    d[f"{k}_G5"] = bool(g5); ok = ok and g5
                    d[f"{k}_num_id"], d[f"{k}_num_ood"], d[f"{k}_n_kept"] = n_id, n_ood, len(o)
                    d[f"{k}_known_kept"], d[f"{k}_unknown_kept"] = int((np.array(labels) >= 0).sum()), int((np.array(labels) < 0).sum())
                if not ok:
                    rep[f"{k}_blocked"] = rep[f"{k}_blocked"] or f"{key}: G1 {d['G1']} G2 {d['G2']} G3 {g3} G4 {g4} G5 {d.get(k + '_G5')}"
                else:
                    out[k][key] = (np.array(paths), np.array(labels, dtype=np.int64))
            rep["domains"][key] = d
            print(st, key, json.dumps({x: v for x, v in d.items() if not any(x.startswith(q) for q in RATIOS if q not in ratios)}), flush=True)
        man["streams"][st] = rep
        for k in ratios:
            if rep[f"{k}_blocked"] is not None:
                continue
            f = EXP / k / f"{st}.npz"
            if f.is_file():
                raise SystemExit(f"{f} exists: lists are never overwritten")
            f.parent.mkdir(parents=True, exist_ok=True)
            arr = {}
            for key, (pp, ll) in out[k].items():
                arr[f"{key}__paths"], arr[f"{key}__labels"] = pp, ll
                arr[f"{key}__batch_idx"] = np.repeat(np.arange(len(ll) // 64), 64)
            np.savez(f, **arr)
            rep[f"{k}_sha256"] = LP.sha256(f)
    EXP.mkdir(parents=True, exist_ok=True)
    mpath.write_text(json.dumps(man, indent=1), encoding="utf-8")
    print(json.dumps({"ratios": {k: man["ratios"][k] for k in ratios},
                      "blocked": {s: {k: man["streams"][s].get(f"{k}_blocked") for k in ratios} for s in a.streams}}))


if __name__ == "__main__":
    main()
