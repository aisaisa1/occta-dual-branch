"""Part 2 inventory on the 5080 (CPU, read-only): LAION-C images for every recorded sample, writable roots and free space,
what is already complete (LAION P1 cache, LAION runs, LAION DINO, IN-C PO_LR_ALL runs), and a GPU-hour estimate.
Writes research_integration/port_5080/PART2_INVENTORY.json.
  python -B -m research_integration.port_5080.part2_inventory
"""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import numpy as np

from research_integration.port_5080 import laion_linux as LL
from research_integration.port_5080 import linux_paths as LP

REPO = Path(__file__).resolve().parents[2]
INC_RUNS = Path(os.environ["VRDD_WORK_ROOT"]) / "DOCO_SM" / "runs"
DINO = Path(os.environ.get("DB0_OUT", "/home/aisya/DOCO_5080_rw/DB0")) / "dinov2_l14_lc"
INC_TAGS = {1: "main", 2: "seed2", 3: "seed3"}
SEC_DOMAIN, SEC_ALL_DOMAIN, SEC_P1_DOMAIN, SEC_DINO_DOMAIN = 106.0, 130.0, 110.0, 60.0  # 5080 s/domain (ALL assumed +20%)


def ncomplete(d):
    return sum((d / k / "COMPLETE.json").is_file() for k in (os.listdir(d) if d.is_dir() else []))


def main():
    p1, work = LL.roots()
    LL.use_laion_prefix()
    inv = {"laion": {}, "inc_po_lr_all": {}, "roots": {"laion_p1": str(p1), "laion_work": str(work), "dino": str(DINO)}}
    todo = {"build_p1_laion": [], "laion_runs": [], "laion_dino": [], "inc_all_runs": []}
    for st in LL.ST:
        z = np.load(LL.list_path(st), allow_pickle=False)
        miss, n = [], 0
        for i, c in enumerate(LL.CORR):
            for p in z[f"{i:02d}_{c}__paths"]:
                n += 1
                try:
                    ok = LP.to_linux(p).is_file()
                except FileNotFoundError:
                    ok = False
                if not ok:
                    miss.append(str(p))
        man = p1.parent / f"P1_5080_MANIFEST_{st}.json"
        mstat = json.loads(man.read_text()).get("result", {}).get("status") if man.is_file() else None
        runs = {f"{arm}_s{sd}": ncomplete(work / "DOCO_SM" / "runs" / LL.TAGS[sd] / st / arm)
                for arm, sds in (("A0", (2, 3)), ("PO_LR", (1, 2, 3)), ("PO_LR_ALL", (1, 2, 3))) for sd in sds}
        dino = sum((DINO / "laion_c" / st / f"{i:02d}_{c}.npz").is_file() for i, c in enumerate(LL.CORR))
        inv["laion"][st] = {"images_checked": n, "images_missing": len(miss), "first_missing": miss[:3], "p1_manifest": mstat,
                            "runs_complete": runs, "dino_domains": dino}
        if mstat != "COMPLETE":
            todo["build_p1_laion"].append(st)
        todo["laion_runs"] += [(st, k, 6 - v) for k, v in runs.items() if v < 6]
        if dino < 6:
            todo["laion_dino"].append((st, 6 - dino))
        allr = {f"s{sd}": ncomplete(INC_RUNS / INC_TAGS[sd] / st / "PO_LR_ALL") for sd in (1, 2, 3)}
        inv["inc_po_lr_all"][st] = allr
        todo["inc_all_runs"] += [(st, k, 15 - v) for k, v in allr.items() if v < 15]
    root = Path(os.environ.get("VRDD_5080_ROOT", str(work.parent)))
    du = shutil.disk_usage(root if root.exists() else work.parent)
    inv["free_gib"] = round(du.free / 2**30, 1)
    inv["dino_dir_is_symlink"] = DINO.is_symlink()
    inv["dino_dir_on_ssd"] = str(DINO.resolve()).startswith("/mnt/data_recovery")
    est = (len(todo["build_p1_laion"]) * 6 * SEC_P1_DOMAIN
           + sum(n * (SEC_ALL_DOMAIN if "ALL" in k else SEC_DOMAIN) for _, k, n in todo["laion_runs"])
           + sum(n for _, n in todo["laion_dino"]) * SEC_DINO_DOMAIN
           + sum(n for _, _, n in todo["inc_all_runs"]) * SEC_ALL_DOMAIN)
    inv["todo"] = todo
    inv["gpu_hours_estimate"] = round(est / 3600, 1)
    inv["need_free_gib"] = round(0.045 * (len(todo["build_p1_laion"]) * 6 + sum(n for _, _, n in todo["laion_runs"]) + sum(n for _, _, n in todo["inc_all_runs"])) + 2, 1)
    (REPO / "research_integration/port_5080/PART2_INVENTORY.json").write_text(json.dumps(inv, indent=1))
    print(json.dumps({k: v for k, v in inv.items() if k != "todo"}, indent=1))
    print("todo counts:", {k: len(v) for k, v in todo.items()}, "gpu_hours_estimate", inv["gpu_hours_estimate"])


if __name__ == "__main__":
    main()
