"""Native OCTTA baseline runner for the RTX 3060 (paper protocol, NO P1): replicates imgnetcXratio_octta.sh (IN-C, sev 5,
ratio 50%) and laioncXseverity_octta.sh (LAION-C sev 3, ORDER_1) exactly: same octta_main.py call, cfg ood_<method>.yaml,
RNG_SEED 1, NUM_EX 5000, NUM_OOD 5000, bs 64, DOCO_BETA 0.5, DOCO_PROMPT_NUM 8. Only the launcher differs (Windows,
sequential, resume-safe: a (method, dataset) whose log already contains the final mean metrics is skipped).
Metrics come from the native evaluator log (Mean Accuracy / AUC_Energy / H-Score_Energy, all four scores logged).

  python -B research_integration/baselines_3060/run_native.py --bench imagenet_c --methods source,tent [--datasets places365]
  python -B research_integration/baselines_3060/run_native.py --bench imagenet_c --methods tent --smoke   (1 domain, timing)
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PY = REPO / "reproduction_setup/.runtime/mamba/envs/doco/python.exe"
DATA = "D:/datasets/DOCO"
OUT = Path("E:/DOCO_BASELINES")
DATASETS = ["places365", "textures", "inaturalist", "sun", "ssb-hard", "ninco_ood_classes"]
HANG_S = 20 * 60   # no log/output change for 20 min -> treat as hung (Windows DataLoader deadlock seen once in EATA smoke)
VIDA_CKPT ="E:/DOCO_CHECKPOINTS/imagent_vit_vida.pt"
LAION_TYPES = ["mosaic", "vertical_lines", "glitched", "luminance", "geometric_shapes", "sticker"]


def done(d: Path) -> bool:
    return any("Mean H-Score_Energy" in p.read_text(encoding="utf-8", errors="ignore") for p in d.glob("*.txt"))


def laion_cfg(method: str, ds: str, tmp: Path) -> Path:
    """Same transformation as laioncXseverity_octta.sh: drop the CORRUPTION block, append the LAION block."""
    base = (REPO / "imagenet/cfgs" / f"ood_{method}.yaml").read_text(encoding="utf-8").splitlines()
    import re
    keep, inb = [], False
    for ln in base:                                  # awk: /^\s*CORRUPTION:/ starts, /^[A-Z_]+:/ ends the block
        if re.match(r"^\s*CORRUPTION:", ln):
            inb = True; continue
        if inb and re.match(r"^[A-Z_]+:", ln):
            inb = False
        if not inb:
            keep.append(ln)
    block = ["CORRUPTION:", "  ID_BENCHMARK: 'laion_c'", "  DATASET: 'imagenet'", f"  OOD_DATASET: '{ds}'",
             "  NUM_OOD_SAMPLES: 5000", "  NUM_EX: 5000", "  SEVERITY:", "    - 3", "  TYPE:"] + \
            [f'  - "{t}"' for t in LAION_TYPES]
    tmp.parent.mkdir(parents=True, exist_ok=True)
    tmp.write_bytes(("\n".join(keep + block) + "\n").encode("utf-8"))
    return tmp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", choices=["imagenet_c", "laion_c"], required=True)
    ap.add_argument("--methods", required=True)
    ap.add_argument("--datasets", default=",".join(DATASETS))
    ap.add_argument("--smoke", action="store_true", help="first domain only, places365, written under smoke/")
    ap.add_argument("--gc", action="store_true", help="launch through gc_main.py (gradient checkpointing, memory only)")
    ap.add_argument("--root", default=None, help="override output sub-root (e.g. gate)")
    ap.add_argument("--extra", default="", help="extra yacs overrides 'K V K V' (gate only)")
    a = ap.parse_args()
    root = OUT / (a.root or ("smoke" if a.smoke else "full")) / a.bench
    for m in a.methods.split(","):
        for ds in (["places365"] if a.smoke else a.datasets.split(",")):
            d = root / m / ds
            if done(d):
                print(f"skip (done) {m}/{ds}", flush=True); continue
            d.mkdir(parents=True, exist_ok=True)
            if a.bench == "imagenet_c":
                cfg = REPO / "imagenet/cfgs" / f"ood_{m}.yaml"
                extra = ["CORRUPTION.ID_BENCHMARK", "imagenet_c"]
            else:
                cfg = laion_cfg(m, ds, OUT / "_tmp_cfg" / f"sev3_{m}_{ds}.yaml")
                extra = ["CORRUPTION.DATASET", "imagenet", "CORRUPTION.ID_BENCHMARK", "laion_c"]
            entry = str(Path(__file__).with_name("gc_main.py")) if a.gc else "octta_main.py"
            cmd = [str(PY), entry, "--cfg", str(cfg), "--data_dir", DATA, "RNG_SEED", "1", *extra,
                   "CORRUPTION.OOD_DATASET", ds, "CORRUPTION.NUM_OOD_SAMPLES", "5000", "CORRUPTION.NUM_EX", "5000",
                   "TEST.BATCH_SIZE", "64", "OPTIM.DOCO_BETA", "0.5", "OPTIM.DOCO_PROMPT_NUM", "8", "SAVE_DIR", str(d)]
            if m == "vida":   # native --checkpoint arg (conf.py:253); local copy of the released ViDA warm-up checkpoint
                cmd[4:4] = ["--checkpoint", VIDA_CKPT]
            cmd += a.extra.split() if a.extra else []
            if a.smoke:
                first = "gaussian_noise" if a.bench == "imagenet_c" else LAION_TYPES[0]
                cmd += ["CORRUPTION.TYPE", f"['{first}']"]
            t0 = time.time()
            print(f"run {m}/{ds} ...", flush=True)
            env = dict(os.environ, HF_HUB_OFFLINE="1", PYTHONNOUSERSITE="1", PYTHONUTF8="1",
                       HF_HOME=str(REPO / "reproduction_setup/.runtime/hf-cache"),
                       TORCH_HOME=str(REPO / "reproduction_setup/.runtime/torch-cache"))   # as run_command.py; no download
            rc, tries = None, 0
            while rc is None or (rc == "HUNG" and tries < 3):
                tries += 1
                if rc == "HUNG":   # keep the hung attempt's logs, start clean (native run is deterministic)
                    hung = OUT / "_failed" / f"hang_{a.bench}_{m}_{ds}_{int(time.time())}"
                    hung.mkdir(parents=True, exist_ok=True)
                    for p in list(d.iterdir()):
                        p.rename(hung / p.name)
                with open(d / "stdout.log", "w", encoding="utf-8") as o, open(d / "stderr.log", "w", encoding="utf-8") as e:
                    pr = subprocess.Popen(cmd, cwd=REPO / "imagenet", stdout=o, stderr=e, env=env)
                    while pr.poll() is None:
                        time.sleep(30)
                        if time.time() - max(f.stat().st_mtime for f in d.iterdir()) > HANG_S:
                            subprocess.run(["taskkill", "/T", "/F", "/PID", str(pr.pid)], capture_output=True)
                            pr.wait(); break
                    rc = pr.returncode if pr.returncode is not None else "HUNG"
                    if time.time() - max(f.stat().st_mtime for f in d.iterdir()) > HANG_S and not done(d):
                        rc = "HUNG"
                if rc not in (0, "HUNG") and "OutOfMemoryError" in (d / "stderr.log").read_text(encoding="utf-8", errors="ignore"):
                    rc = "HUNG"   # Windows WDDM spurious OOM under system-commit pressure: retry (deterministic run)
                    time.sleep(90)
                print(f"  attempt {tries}: rc={rc}", flush=True)
            st = {"method": m, "dataset": ds, "bench": a.bench, "rc": rc, "wall_s": time.time() - t0, "smoke": a.smoke,
                  "cmd": cmd}
            (d / "process_status.json").write_text(json.dumps(st, indent=1), encoding="utf-8")
            print(f"  rc={rc} wall={st['wall_s'] / 60:.1f} min", flush=True)
            if rc != 0:
                print(f"  FAILED {m}/{ds}; see {d / 'stderr.log'}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
