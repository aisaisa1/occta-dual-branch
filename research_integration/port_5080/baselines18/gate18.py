"""PART 18 copy of k2_plugin/gate_wrapper.py (output path only: BASELINES_18/gates/<bench>_<m>_<ds>.json). PART 10 wrapper gate (PART 6 contract): native octta_main.py and the wrapped runner on the same single domain must log
identical step metrics (every line of log_step_metrics, timestamps stripped) and the wrapper's metrics dict must give the
same printed values. Inputs: <K2P_ROOT>/gate_native/... and <K2P_ROOT>/gate_wrapped/... (launch.py --root gate_*).
  python -B research_integration/port_5080/baselines18/gate18.py <bench> <method> <dataset>
"""
import json
import os
import re
import sys
from pathlib import Path

base = Path(os.environ.get("K2P_ROOT", str(Path(os.environ["VRDD_5080_ROOT"]) / "K2_PLUGIN")))
bench, m, ds = sys.argv[1:4]


def lines(d):
    logs = [p for p in d.glob("*.txt")]
    if not logs:
        return None
    out = []
    for ln in logs[0].read_text(errors="ignore").splitlines():
        t = re.sub(r"^\[[^\]]*\] \[[^\]]*\]: ", "", ln)
        if re.match(r"^(\[[a-z_]+\d\]: ACC=|  \[(Entropy|MLS|Energy|MSP)\]:)", t):
            out.append(t)
    return out


a = lines(base / "gate_native" / bench / m / "s1" / ds)
b = lines(base / "gate_wrapped" / bench / m / "s1" / ds)
res = {"native_lines": a, "wrapped_lines": b, "identical": bool(a and b and a == b)}
dom = sorted((base / "gate_wrapped" / bench / m / "s1" / ds).glob("00_*.json"))
if dom:
    r = json.loads(dom[0].read_text())
    res.update({"order_verified": r["order_verified"], "order_rule": r["order_rule"], "finite": r["finite"], "n": r["n"]})
out = Path(__file__).resolve().parents[1] / "BASELINES_18/gates" / f"{bench}_{m}_{ds}.json"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(res, indent=1))
print(json.dumps({k: v for k, v in res.items() if not k.endswith("_lines")}))
sys.exit(0 if res["identical"] and res.get("order_verified") else 4)
