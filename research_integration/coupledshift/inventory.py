"""CoupledShift-OCTTA feasibility inventory (CPU, READ-ONLY: lists and counts files, writes one JSON + one CSV report).

For every corruption x severity it records whether the ID set (ImageNet-C, ImageNet-LAION-5K) and every OOD-C / OOD-L set
used by imagenet/octta_data.py exists, its image count, and a sha256 of the sorted relative file list (no image is opened,
copied, moved or generated). Also records the clean OOD sources if present (needed to generate missing severities later).
  python -B -m research_integration.coupledshift.inventory --root "/media/aisya/Data/Dual Branch/data" --out reports/coupledshift
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

CORR = ["gaussian_noise", "shot_noise", "impulse_noise", "defocus_blur", "glass_blur", "motion_blur", "zoom_blur", "snow",
        "frost", "fog", "brightness", "contrast", "elastic_transform", "pixelate", "jpeg_compression"]
EXT = {".jpg", ".jpeg", ".png", ".JPEG", ".JPG", ".PNG"}
C_SETS = {"ImageNet-C": "", "PLACES365-C": "val_256", "iNaturalist-C": "images", "SUN-C": "images", "Textures-C": "images",
          "NINCO_OOD_classes-C": "images", "SSB-Hard-C": "images"}
L_SETS = ["ImageNet-LAION-5K", "Places365-L-6k", "iNaturalist-L-6k", "SUN-L-6k", "Textures-L-6k", "NINCO_OOD_classes-L-6k",
          "SSB-Hard-L-6k"]
CLEAN_HINTS = ["ImageNet/val", "ImageNet/train", "Places365", "places365", "iNaturalist", "SUN", "Textures", "dtd", "NINCO",
               "SSB-Hard", "ssb_hard"]


def scan(d: Path):
    if not d.is_dir():
        return None
    files = []
    for dp, _, fs in os.walk(d):
        for f in fs:
            if Path(f).suffix in EXT:
                files.append(os.path.relpath(os.path.join(dp, f), d).replace("\\", "/"))
    files.sort()
    hs = hashlib.sha256("\n".join(files).encode()).hexdigest()
    return {"n": len(files), "list_sha256": hs}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    root, out = Path(a.root), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, sub in C_SETS.items():
        for c in CORR:
            for s in range(1, 6):
                d = root / name / c / str(s)
                if sub:
                    d = d / sub
                r = scan(d)
                rows.append({"family": "C", "set": name, "corruption": c, "severity": s, "path": str(d),
                             "exists": r is not None, "n": r["n"] if r else 0, "list_sha256": r["list_sha256"] if r else ""})
    for name in L_SETS:
        base = root / name
        corrs = sorted(p.name for p in base.iterdir() if p.is_dir()) if base.is_dir() else []
        for c in corrs:
            for lvl in sorted(p.name for p in (base / c).iterdir() if p.is_dir()):
                r = scan(base / c / lvl)
                rows.append({"family": "L", "set": name, "corruption": c, "severity": lvl, "path": str(base / c / lvl),
                             "exists": r is not None, "n": r["n"] if r else 0, "list_sha256": r["list_sha256"] if r else ""})
        if not corrs:
            rows.append({"family": "L", "set": name, "corruption": "", "severity": "", "path": str(base), "exists": False, "n": 0, "list_sha256": ""})
    clean = {}
    for hnt in CLEAN_HINTS:
        d = root / hnt
        if d.is_dir():
            r = scan(d)
            clean[hnt] = r
    with open(out / "INVENTORY.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    summ = {}
    for r in rows:
        if r["family"] == "C":
            k = f"{r['set']}"
            summ.setdefault(k, {}).setdefault(f"s{r['severity']}", 0)
            summ[k][f"s{r['severity']}"] += int(r["exists"] and r["n"] > 0)
    (out / "INVENTORY.json").write_text(json.dumps({"root": str(root), "C_complete_corruptions_per_severity": summ,
                                                    "clean_sources": clean, "n_rows": len(rows)}, indent=1))
    print("C family: number of corruptions (of 15) present per severity")
    for k, v in summ.items():
        print(f"  {k:22s} " + " ".join(f"{s}:{v.get(s, 0):2d}" for s in ("s1", "s2", "s3", "s4", "s5")))
    print("L family:")
    for name in L_SETS:
        lv = sorted({str(r["severity"]) for r in rows if r["set"] == name and r["exists"]})
        nc = len({r["corruption"] for r in rows if r["set"] == name and r["exists"]})
        print(f"  {name:24s} corruptions {nc}, levels {lv}")
    print("clean sources found: " + ", ".join(f"{k} ({v['n']})" for k, v in clean.items()) if clean else "clean sources found: none")


if __name__ == "__main__":
    main()
