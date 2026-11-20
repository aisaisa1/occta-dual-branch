"""MN amendment M2: path attribution for ADD_RAND vs A0 (PROTOCOL §5 rule, unchanged). CPU only."""
import json
from pathlib import Path
import numpy as np
from research_integration.geo_full_continual import geo_lib as G
from research_integration.moment_noise import summarize_mn as S
HERE = Path(__file__).resolve().parent
D = {a: S.load(a) for a in ("A0", "ADD_RAND")}
if any(v is None for v in D.values()):
    print("INCOMPLETE"); raise SystemExit(1)
keys = ("acc", "auc", "h", "acc_pre_all", "auc_pre_all", "h_pre_all", "acc_post_all", "auc_post_all", "h_post_all")
macro = {a: {k: 100 * float(np.mean([r[k] for r in D[a]])) for k in keys} for a in D}
dl = {k: S.mean_delta(D["ADD_RAND"], D["A0"], k) for k in keys}
r = dl["auc_post_all"] / dl["auc"] if dl["auc"] > 0 else float("nan")
lab = "STATE-DOMINANT" if r >= 0.5 else ("PATH-DOMINANT" if r <= 0.25 else "MIXED")
pos = {k: int(sum(x[k] > y[k] for x, y in zip(D["ADD_RAND"], D["A0"]))) for k in ("h", "auc", "h_post_all", "auc_post_all")}
res = {"macro": macro, "delta_ADD_RAND_minus_A0": dl, "auroc_state_ratio": r, "attribution": lab, "domains_positive": pos, "tau_pp": G.TAU}
(HERE / "results").mkdir(exist_ok=True)
(HERE / "results" / "PATH_ATTRIBUTION.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
print(json.dumps(res, indent=1))
