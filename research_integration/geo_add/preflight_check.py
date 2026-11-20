"""GEO-ADD preflight verdicts (PROTOCOL §4 items 3-5) from run outputs. Exit 0 only if all PASS."""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
GEOFC = HERE.parent / "geo_full_continual" / "runs"
R = HERE / "runs"


def load(p):
    z = np.load(p / "outputs.npz")
    return {k: z[k] for k in z}


def eq(a, b):
    return set(a) == set(b) and all(np.array_equal(a[k], b[k]) for k in a)


def st(p):
    return json.loads((p / "run_state.json").read_text())


res = {}
res["3_equivalence_GEO_vs_GEOFC_det1"] = eq(load(R / "equiv/places365/GEO/00_gaussian_noise"), load(GEOFC / "det1/GEO/00_gaussian_noise"))
a0 = R / "preflight/places365/A0"
s0 = st(a0 / "00_gaussian_noise")
res["4a_A0_d0_full_parity"] = s0["status"] == "COMPLETE" and s0["gates"]["batches"] == 156 and bool(s0["gates"].get("A0_boundary_equals_P1")) \
    and bool(s0["gates"].get("A0_metrics_equal_P1"))
s1 = st(a0 / "01_shot_noise")
res["4b_A0_d1_resume_parity_10_batches"] = s1["status"] == "PARTIAL_COMPLETE" and s1["gates"]["batches"] == 10
res["5_determinism_ADD_RAND"] = eq(load(R / "det1/places365/ADD_RAND/00_gaussian_noise"), load(R / "det2/places365/ADD_RAND/00_gaussian_noise"))
for arm in ("ADD", "DROP", "ADD_RAND"):
    p = R / ("det1" if arm == "ADD_RAND" else "smoke") / "places365" / arm / "00_gaussian_noise"
    s = st(p)
    res[f"6_gates_{arm}_10_batches"] = s["status"] == "PARTIAL_COMPLETE" and s["gates"]["batches"] == 10 and \
        bool(s["gates"].get("first_batch_own_mask_equals_P1"))
# ADD vs GEO on batch 0 (identical state): ADD must be a superset of the GEO-FC own mask and contain all GEO swap-ins
g = load(GEOFC / "det1/GEO/00_gaussian_noise")
add = load(R / "smoke/places365/ADD/00_gaussian_noise")
res["6b_ADD_batch0_equals_own_union_geo"] = bool(np.array_equal(add["used"][:64], g["own"][:64] | g["used"][:64]))
drop = load(R / "smoke/places365/DROP/00_gaussian_noise")
res["6c_DROP_batch0_equals_own_and_geo"] = bool(np.array_equal(drop["used"][:64], g["own"][:64] & g["used"][:64]))
print(json.dumps(res, indent=1))
(HERE / "results").mkdir(exist_ok=True)
(HERE / "results" / "PREFLIGHT.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
sys.exit(0 if all(res.values()) else 1)
