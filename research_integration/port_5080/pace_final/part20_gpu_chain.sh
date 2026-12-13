#!/usr/bin/env bash
# PART 20 GPU queue after X9: source300 forward (X14/X16) -> X5 wrapper gate -> X5 (P1 baselines) -> X6. One GPU job at a time.
set -uo pipefail
cd "$(dirname "$0")/../../.."
source research_integration/port_5080/online/env_p11.sh
L=research_integration/port_5080/PACE_FINAL/21_baselines_p1/logs; mkdir -p $L
say() { echo "$(date '+%F %T') $*" | tee -a $L/gpu_chain.txt; }
idle() { while [ "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)" -ne 0 ]; do sleep 30; done; }
idle; say "source300"
[ -f $VRDD_5080_ROOT/PART20/source300_logits.npz ] || python -B -m research_integration.port_5080.pace_final.part20_source300 >> $L/source300.log 2>&1 || say "source300 FAILED"
say "X5 gate"
python -B research_integration/port_5080/pace_final/part20_x5_launch.py --gate >> $L/x5_gate.log 2>&1
python -B - <<'PY' >> $L/x5_gate.log 2>&1
import json, os, sys, numpy as np
from pathlib import Path
B = Path(os.environ["VRDD_5080_ROOT"])
ref = {"eataunient": B/"K2_PLUGIN/runs/imagenet_c/eataunient/s1/places365", "ostta": B/"K2_PLUGIN/runs/imagenet_c/ostta/s1/places365",
       "dpcore": B/"BASELINES_18/runs/imagenet_c/dpcore/s1/places365"}
res = {}
for m, r in ref.items():
    g = B/"PART20/X5/gate_p20/imagenet_c"/m/"s1/places365"
    try:
        a, b = np.load(g/"00_gaussian_noise.npz"), np.load(r/"00_gaussian_noise.npz")
        ja = json.loads((g/"00_gaussian_noise.json").read_text())["metrics"]; jb = json.loads((r/"00_gaussian_noise.json").read_text())["metrics"]
        dm = max(abs(ja[k]-jb[k]) for k in jb if k in ja and isinstance(jb[k], (int, float)))
        res[m] = {"logits_max_abs": float(np.abs(a["logits"]-b["logits"]).max()), "labels_equal": bool(np.array_equal(a["labels"], b["labels"])),
                  "metrics_max_abs": float(dm), "pass": bool(np.array_equal(a["labels"], b["labels"]) and dm <= 1e-6)}
    except Exception as e:
        res[m] = {"pass": False, "error": str(e)}
out = Path("research_integration/port_5080/PACE_FINAL/21_baselines_p1/wrapper_gate.json"); out.write_text(json.dumps(res, indent=1))
print("GATE", json.dumps(res)); sys.exit(0 if all(v["pass"] for v in res.values()) else 1)
PY
gate=$?
ok=$(python3 -c "import json;d=json.load(open('research_integration/port_5080/PACE_FINAL/21_baselines_p1/wrapper_gate.json'));print(','.join(m for m,v in d.items() if v['pass']))")
say "X5 gate rc=$gate passing=$ok"
if [ -n "$ok" ]; then
  say "X5 start ($ok)"
  python -B research_integration/port_5080/pace_final/part20_x5_launch.py --methods "$ok" >> $L/x5_runs.log 2>&1
  say "X5 end rc=$?"
fi
say "X6 start"
bash research_integration/port_5080/pace_final/part20_x6_chain.sh >> $L/x6.out 2>&1
say "GPU CHAIN DONE"
