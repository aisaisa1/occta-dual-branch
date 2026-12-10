"""PART 18 (A18): COST_ESTIMATE.json from the smoke log (wrapped IN-C places365 domain 0 and LAION domain 0, GPU idle).
Upper bound per tier = smoke wall (one domain incl. process start, model load and source statistics) x domains x 6 streams;
lower bound subtracts the source-method load overhead (the process start + load part of a 1-domain run, estimated as the
'source' smoke wall, which has no adaptation). Shared-GPU hours are not measured: expected >= idle (stated)."""
import json
import re
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "BASELINES_18"
rows = [ln.split("\t") for ln in (OUT / "smoke18.log").read_text().splitlines() if "\twall_s=" in ln]
wall = {}
for r in rows:
    m, root, rc = r[1], r[2], r[4]
    if rc == "rc=0" and root in ("gate_wrapped", "smoke_laion"):
        wall[(m, root)] = int(re.search(r"wall_s=(\d+)", "\t".join(r)).group(1))
load = {"gate_wrapped": wall.get(("source", "gate_wrapped"), 0), "smoke_laion": wall.get(("source", "smoke_laion"), 0)}
res = {"note": __doc__, "methods": {}}
for m in sorted({k[0] for k in wall}, key=lambda x: [k[0] for k in wall].index(x)):
    e = {}
    for root, tier, nd in (("gate_wrapped", "B1_imagenet_c", 15), ("smoke_laion", "B2_laion_c", 6)):
        if (m, root) in wall:
            w = wall[(m, root)]
            e[tier] = {"smoke_wall_s": w, "hours_upper_idle": round(w * nd * 6 / 3600, 2),
                       "hours_lower_idle": round(((w - load[root]) * nd + load[root]) * 6 / 3600, 2), "hours_shared": "not measured (>= idle)"}
    res["methods"][m] = e
tot = lambda k: round(sum(v[t][k] for v in res["methods"].values() for t in v), 2)
res["total_hours_upper_idle"], res["total_hours_lower_idle"] = tot("hours_upper_idle"), tot("hours_lower_idle")
res["blocked"] = {"vida": "checkpoint missing (INVENTORY.md)"}
(OUT / "COST_ESTIMATE.json").write_text(json.dumps(res, indent=1) + "\n")
print(json.dumps({m: {t: (x["hours_lower_idle"], x["hours_upper_idle"]) for t, x in v.items()} for m, v in res["methods"].items()}))
print(res["total_hours_lower_idle"], res["total_hours_upper_idle"])
