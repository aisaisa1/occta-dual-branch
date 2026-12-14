"""PART 20 X5 GPU launcher: native UniEnt (eataunient), DPCore, OSTTA with P1 (part20_native_p1.py, PART20_P1=1), IN-C sev 5 and
LAION-C int 3, seed 1, 6 OOD streams; same command as k2_plugin/launch.py (cfg ood_<m>.yaml, NUM_EX 5000, NUM_OOD 5000,
bs 64, DOCO_BETA 0.5, DOCO_PROMPT_NUM 8; LAION cfg by run_native.laion_cfg). One stream per process, resume-safe,
OOM retry once, failures moved (never deleted).
  --gate : wrapper gate, PART20_P1=0, places365 / gaussian_noise only, root gate_p20 (compare with PART 10 / PART 18 logits)
  python -B research_integration/port_5080/pace_final/part20_x5_launch.py [--gate] [--methods eataunient,dpcore,ostta]
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from research_integration.baselines_3060 import run_native as RN  # noqa: E402

BASE = Path(os.environ["VRDD_5080_ROOT"]) / "PART20" / "X5"
DATA = os.environ["VRDD_DATA_ROOT"]
WRAP = REPO / "research_integration/port_5080/pace_final/part20_native_p1.py"


def gpu_idle():
    while subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip():
        time.sleep(30)


def run_one(bench, m, ds, root, p1, types=""):
    d = root / bench / m / "s1" / ds
    if (d / "STREAM.json").is_file() and json.loads((d / "STREAM.json").read_text()).get("complete"):
        print(f"skip (complete) {bench} {m}/{ds}", flush=True); return "SKIP"
    for attempt in (1, 2):
        if d.exists() and any(d.iterdir()):
            f = root / "failures" / f"{bench}_{m}_{ds}_{time.strftime('%Y%m%d_%H%M%S')}"
            f.parent.mkdir(parents=True, exist_ok=True); shutil.move(str(d), str(f))
        d.mkdir(parents=True, exist_ok=True)
        if bench == "imagenet_c":
            cfg = REPO / "imagenet/cfgs" / f"ood_{m}.yaml"; extra = ["CORRUPTION.ID_BENCHMARK", "imagenet_c"]
        else:
            cfg = RN.laion_cfg(m, ds, BASE / "_tmp_cfg" / f"sev3_{m}_{ds}.yaml")
            extra = ["CORRUPTION.DATASET", "imagenet", "CORRUPTION.ID_BENCHMARK", "laion_c"]
        if types:
            extra += ["CORRUPTION.TYPE", str(types.split(","))]
        cmd = [sys.executable, "-B", str(WRAP), "--cfg", str(cfg), "--data_dir", DATA, "RNG_SEED", "1", *extra,
               "CORRUPTION.OOD_DATASET", ds, "CORRUPTION.NUM_OOD_SAMPLES", "5000", "CORRUPTION.NUM_EX", "5000",
               "TEST.BATCH_SIZE", "64", "OPTIM.DOCO_BETA", "0.5", "OPTIM.DOCO_PROMPT_NUM", "8", "SAVE_DIR", str(d)]
        env = dict(os.environ, K2P_OUT=str(d), PART20_P1="1" if p1 else "0"); env.pop("SSLKEYLOGFILE", None)
        gpu_idle()
        t0 = time.time()
        with open(d / "stdout.log", "w") as fo:
            rc = subprocess.call(cmd, cwd=REPO / "imagenet", stdout=fo, stderr=subprocess.STDOUT, env=env)
        (d / "launch.json").write_text(json.dumps({"cmd": cmd, "rc": rc, "wall_s": time.time() - t0, "attempt": attempt, "p1": p1}, indent=1))
        if rc == 0 and (d / "STREAM.json").is_file():
            print(f"OK {bench} {m}/{ds} {time.time() - t0:.0f}s", flush=True); return "OK"
        oom = "out of memory" in (d / "stdout.log").read_text(errors="ignore").lower()
        print(f"FAIL {bench} {m}/{ds} rc={rc} oom={oom} attempt={attempt}", flush=True)
        if not oom:
            break
    return "BLOCKED"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gate", action="store_true")
    ap.add_argument("--methods", default="eataunient,dpcore,ostta")
    ap.add_argument("--benches", default="imagenet_c,laion_c")
    a = ap.parse_args()
    status = {}
    if a.gate:
        for m in a.methods.split(","):
            status[m] = run_one("imagenet_c", m, "places365", BASE / "gate_p20", False, "gaussian_noise")
    else:
        for bench in a.benches.split(","):
            for m in a.methods.split(","):
                for ds in RN.DATASETS:
                    status[f"{bench}/{m}/{ds}"] = run_one(bench, m, ds, BASE / "runs_p1", True)
    print("STATUS", json.dumps(status), flush=True)


if __name__ == "__main__":
    main()
