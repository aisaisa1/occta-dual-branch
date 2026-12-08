"""R1 / RTL identification on RTX 5080 stored logits (amendment RTL-A1 to PILOT_RTL_ID.md). CPU only.

The frozen code `pilot_rtl_id.py` (K2F, RTL, ARMS, run, report; constants BS 64, RHO 0.99, LAM 1e-3; decision rules) is
imported unchanged. Only its data roots are replaced, in memory, by the 5080 ones (the same roots as tables_part2.py):
  dev   IN-C  runs $VRDD_WORK_ROOT/DOCO_SM/runs (main / seed2 / seed3), DINOv2 $DB0_OUT/dinov2_l14_lc/<stream>
  laion LAION runs $VRDD_5080_ROOT/work_laion/DOCO_SM/runs (L_main / seed2_laion / seed3_laion),
        DINOv2 $DB0_OUT/dinov2_l14_lc/laion_c/<stream>
Parity gate (RTL-A1, before any verdict): the reference arms T and P, averaged like the paper tables, must equal
TABLES_PART2_5080.json 'TRIADE+DINOv2+K2|avg|*' and 'F+K2+DINOv2|avg|*' (table1 for dev, table2 for laion) to <= 1e-9.
Gate fail -> BLOCKED, no verdict printed.
  python -B -m research_integration.strong_method.diag.pilot_rtl_id_5080 dev|laion
Writes research_integration/strong_method/logs/pilot_rtl_<stage>_5080.{md,json}.
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import sys
from pathlib import Path

import numpy as np

from research_integration.strong_method.diag import pilot_rtl_id as PR

REPO = Path(__file__).resolve().parents[3]
LOGS = REPO / "research_integration/strong_method/logs"
DB0 = Path(os.environ["DB0_OUT"])
ROOTS = {"dev": (Path(os.environ["VRDD_WORK_ROOT"]) / "DOCO_SM/runs", DB0, "dinov2_l14_lc", "table1"),
         "laion": (Path(os.environ["VRDD_5080_ROOT"]) / "work_laion/DOCO_SM/runs", DB0, "dinov2_l14_lc/laion_c", "table2")}


def main(stage):
    runs, droot, sub, tkey = ROOTS[stage]
    PR.RUNS, PR.DROOT = runs, droot
    _, tags, keys = PR.BENCH[stage]
    PR.BENCH = {**PR.BENCH, stage: (sub, tags, keys)}
    res, corr = PR.run(stage)
    ref = json.loads((REPO / "research_integration/port_5080/TABLES_PART2_5080.json").read_text())[tkey]
    U = {a: np.array([np.mean(v, 0) for _, v in sorted(res[a].items())]) for a in ("T", "P")}
    gate = {}
    for arm, name in (("T", "TRIADE+DINOv2+K2"), ("P", "F+K2+DINOv2")):
        m = U[arm].mean(0)
        for j, met in enumerate(("acc", "auroc", "h")):
            gate[f"{arm}|{met}"] = {"rtl": float(m[j]), "tables_part2": ref[f"{name}|avg|{met}"],
                                    "abs_diff": abs(float(m[j]) - ref[f"{name}|avg|{met}"])}
    ok = all(g["abs_diff"] <= 1e-9 for g in gate.values())
    LOGS.mkdir(parents=True, exist_ok=True)
    out = {"stage": stage, "machine": "RTX 5080", "amendment": "RTL-A1", "parity_gate": {"pass": ok, "rows": gate}}
    if not ok:
        (LOGS / f"pilot_rtl_{stage}_5080.json").write_text(json.dumps({**out, "verdict": "BLOCKED (parity gate)"}, indent=1))
        (LOGS / f"pilot_rtl_{stage}_5080.md").write_text(f"# R1 / RTL {stage} (5080): BLOCKED, parity gate failed\n\n```\n"
                                                        + json.dumps(gate, indent=1) + "\n```\n")
        print("BLOCKED parity gate", json.dumps(gate)); sys.exit(2)
    legacy = LOGS / f"pilot_rtl_{stage}.json"
    had_legacy = legacy.exists()
    old = legacy.read_bytes() if had_legacy else None
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        PR.report(stage, res, corr)
    rep = json.loads(legacy.read_text())
    if had_legacy:
        legacy.write_bytes(old)  # never overwrite an existing (3060) result file
    else:
        legacy.replace(LOGS / f"pilot_rtl_{stage}_5080.json")  # created by PR.report in this process: moved, then rewritten
    txt = buf.getvalue().replace("RTX 3060", "RTX 5080 (amendment RTL-A1)")
    gtxt = "\n".join(f"| {k} | {v['rtl']:.6f} | {v['tables_part2']:.6f} | {v['abs_diff']:.1e} |" for k, v in gate.items())
    txt += ("\n## Parity gate (RTL-A1)\n\n| arm / metric | RTL reference arm | TABLES_PART2_5080 | abs diff |\n|---|---|---|---|\n"
            + gtxt + "\n\n**PASS**\n")
    (LOGS / f"pilot_rtl_{stage}_5080.md").write_text(txt)
    (LOGS / f"pilot_rtl_{stage}_5080.json").write_text(json.dumps({**out, **rep}, indent=1))
    print(txt)


if __name__ == "__main__":
    s = sys.argv[1]
    assert s in ROOTS
    main(s)
