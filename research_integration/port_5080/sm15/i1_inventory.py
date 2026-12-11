"""PART 19 section 1.5: read-only inventory of the LAION-C intensity-1 files on the 5080.

Maps each canonical 3060 path of p1_samples/laion1_<stream>.npz to the 5080 data root exactly as laion_linux does for
intensity 3 (use_laion_prefix + linux_paths.to_linux) and counts the files that exist. Nothing is generated, copied or
written except the inventory JSON.
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from research_integration.port_5080 import laion_linux as LL
from research_integration.port_5080 import linux_paths as LP

HERE = Path(__file__).resolve().parents[1]
OUT = HERE / "PACE_FINAL" / "19_triade_fcs" / "I1_INVENTORY.json"


def main():
    LL.use_laion_prefix()
    res = {"data_root": str(LP.DATA_ROOT), "prefix": LL.LAION_PREFIX, "expected_per_domain": 9984,
           "expected_total": 359424, "streams": {}}
    total_ok = 0
    for st in LL.ST:
        z = np.load(HERE / "p1_samples" / f"laion1_{st}.npz", allow_pickle=True)
        doms = sorted({k.split("__")[0] for k in z.files})
        sres = {}
        for d in doms:
            paths = z[f"{d}__paths"]
            ok, miss_dirs, examples = 0, Counter(), []
            for p in paths:
                try:
                    f = LP.to_linux(str(p))
                    if f.is_file():
                        ok += 1
                        continue
                except (FileNotFoundError, RuntimeError):
                    pass
                s = str(p).replace("\\", "/")
                miss_dirs["/".join(s.split("/")[:-2])] += 1
                if len(examples) < 3:
                    examples.append(str(p))
            sres[d] = {"n": int(len(paths)), "exist": ok, "missing": int(len(paths) - ok),
                       "missing_by_dir": dict(miss_dirs.most_common(20)), "missing_examples": examples}
            total_ok += ok
            print(st, d, ok, len(paths) - ok, flush=True)
        res["streams"][st] = sres
    res["total_exist"] = total_ok
    res["total_missing"] = res["expected_total"] - total_ok
    res["complete"] = res["total_missing"] == 0
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8", newline="\n")
    print("I1 total exist", total_ok, "missing", res["total_missing"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
