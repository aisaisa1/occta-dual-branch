"""PART 10 (A10) launcher for native OCTTA runs on the 5080 (one stream per process, sequential).

Same command as baselines_3060/run_native.py (imgnetcXratio_octta.sh / laioncXseverity_octta.sh: cfg ood_<m>.yaml, RNG_SEED,
NUM_EX 5000, NUM_OOD 5000, bs 64, DOCO_BETA 0.5, DOCO_PROMPT_NUM 8; LAION cfg built by run_native.laion_cfg), on Linux.
  --entry wrapped : k2_plugin/run_native_logits.py (read-only logit dump)   [default]
  --entry native  : imagenet/octta_main.py unchanged (wrapper gate only)
A stream whose STREAM.json says complete is skipped. A failed stream directory is moved to <root>/failures/ (never deleted)
and retried once if the log shows CUDA OOM; a second failure -> BLOCKED for that (method, stream).
  python -B research_integration/port_5080/k2_plugin/launch.py --bench imagenet_c --methods ostta [--datasets places365]
      [--seed 1] [--root runs] [--types gaussian_noise] [--entry native]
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
from research_integration.baselines_3060 import run_native as RN  # noqa: E402  (laion_cfg, DATASETS)

BASE = Path(os.environ.get("K2P_ROOT", str(Path(os.environ["VRDD_5080_ROOT"]) / "K2_PLUGIN")))
DATA = os.environ["VRDD_DATA_ROOT"]


def run_one(a, m, ds, root):
    d = root / a.bench / m / f"s{a.seed}" / ds
    if (d / "STREAM.json").is_file() and json.loads((d / "STREAM.json").read_text()).get("complete"):
        print(f"skip (complete) {m}/{ds}", flush=True); return "SKIP"
    for attempt in (1, 2):
        if d.exists() and any(d.iterdir()):
            f = root / "failures" / f"{a.bench}_{m}_s{a.seed}_{ds}_{time.strftime('%Y%m%d_%H%M%S')}"
            f.parent.mkdir(parents=True, exist_ok=True); shutil.move(str(d), str(f))
        d.mkdir(parents=True, exist_ok=True)
        if a.bench == "imagenet_c":
            cfg = REPO / "imagenet/cfgs" / f"ood_{m}.yaml"; extra = ["CORRUPTION.ID_BENCHMARK", "imagenet_c"]
        else:
            cfg = RN.laion_cfg(m, ds, BASE / "_tmp_cfg" / f"sev3_{m}_{ds}.yaml")
            extra = ["CORRUPTION.DATASET", "imagenet", "CORRUPTION.ID_BENCHMARK", "laion_c"]
        if a.types:
            extra += ["CORRUPTION.TYPE", str(a.types.split(","))]
        entry = (str(REPO / "research_integration/port_5080/k2_plugin/run_native_logits.py") if a.entry == "wrapped"
                 else "octta_main.py")
        if a.gc:  # PART 18 (A18): gradient checkpointing (memory only), only after a plain OOM twice
            entry = [str(REPO / "research_integration/port_5080/baselines18/gc_run.py"), entry]
        else:
            entry = [entry]
        cmd = [sys.executable, "-B", *entry, "--cfg", str(cfg), "--data_dir", DATA, "RNG_SEED", str(a.seed), *extra,
               "CORRUPTION.OOD_DATASET", ds, "CORRUPTION.NUM_OOD_SAMPLES", "5000", "CORRUPTION.NUM_EX", "5000",
               "TEST.BATCH_SIZE", "64", "OPTIM.DOCO_BETA", "0.5", "OPTIM.DOCO_PROMPT_NUM", "8", "SAVE_DIR", str(d)]
        env = dict(os.environ, K2P_OUT=str(d))
        env.pop("SSLKEYLOGFILE", None)
        t0 = time.time()
        with open(d / "stdout.log", "w") as fo:
            rc = subprocess.call(cmd, cwd=REPO / "imagenet", stdout=fo, stderr=subprocess.STDOUT, env=env)
        (d / "launch.json").write_text(json.dumps({"cmd": cmd, "rc": rc, "wall_s": time.time() - t0, "attempt": attempt,
                                                   "entry": a.entry, "gc": a.gc}, indent=1))
        ok = rc == 0 and (a.entry == "native" or (d / "STREAM.json").is_file())
        if ok:
            print(f"OK {m}/{ds} {time.time() - t0:.0f}s", flush=True); return "OK"
        oom = "out of memory" in (d / "stdout.log").read_text(errors="ignore").lower()
        print(f"FAIL {m}/{ds} rc={rc} oom={oom} attempt={attempt}", flush=True)
        if not oom:
            break
    return "BLOCKED"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", choices=["imagenet_c", "laion_c"], required=True)
    ap.add_argument("--methods", required=True)
    ap.add_argument("--datasets", default=",".join(RN.DATASETS))
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--root", default="runs")
    ap.add_argument("--types", default="")
    ap.add_argument("--entry", choices=["wrapped", "native"], default="wrapped")
    ap.add_argument("--gc", action="store_true", help="PART 18: run through baselines18/gc_run.py (timm grad checkpointing)")
    a = ap.parse_args()
    root = BASE / a.root
    status = {}
    for m in a.methods.split(","):
        for ds in a.datasets.split(","):
            status[f"{m}/{ds}"] = run_one(a, m, ds, root)
    print("STATUS", json.dumps(status), flush=True)
    if any(v == "BLOCKED" for v in status.values()):
        sys.exit(3)


if __name__ == "__main__":
    main()
