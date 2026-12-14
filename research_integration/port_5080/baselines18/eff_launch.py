"""PART 18 (A18) section 3 efficiency runner: every row x bench x repeat in a fresh process, GPU idle before each start,
per-process NVML peak sampled every 50 ms by `nvidia-smi --query-compute-apps=pid,used_memory -lms 50` (pynvml is not
installed; no download). Resume-safe: a (row, bench, repeat) already in efficiency_runs.csv with status OK is skipped.
Order: per repeat r, the row list is rotated by (r - 1) * len(rows) // 3 (rows of a cyclic Latin square, as PART 11 A3).
  python -B research_integration/port_5080/baselines18/eff_launch.py [--reps 3] [--one-rep cotta] [--rows tent,PACE]
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from research_integration.baselines_3060 import run_native as RN  # noqa: E402  (laion_cfg)

BASE = Path(os.environ.get("K2P_ROOT", str(Path(os.environ["VRDD_5080_ROOT"]) / "BASELINES_18")))
DATA = os.environ["VRDD_DATA_ROOT"]
OUTD = REPO / "research_integration/port_5080/BASELINES_18"
CSV = Path(os.environ.get("EFF18_CSV", str(OUTD / "efficiency_runs.csv")))
COLS = ["row", "method", "bench", "repeat", "order", "s_domain01", "ms_img", "nvml_peak_mib", "torch_alloc_peak_mib",
        "torch_reserved_peak_mib", "gpu_idle_check", "git_commit", "config_hash", "status"]
NATIVE = ["source", "tent", "eata", "eatacome", "sar", "sarcome", "ostta", "eataunient", "stamp", "dpcore", "cotta", "vida", "doco"]
OURS = {"DOCO+P1": "A0", "PACE w/o DINOv2": "VIT_K2", "DOCO+DINOv2": "A0_DINO", "PACE": "PACE",
        "TRIADE branch PO_LR_ALL+K2": "PO_LR_ALL_K2", "DINOv2-L alone": "DINO_ALONE"}
GC_ROWS = {"cotta (GC)": "cotta"}  # plain OOM at 16 GB (smoke18.log); plain attempt recorded once per bench as row "cotta"
BLOCKED = {"vida": "BLOCKED: ViDA checkpoint missing (INVENTORY.md)"}
TYPES = {"imagenet_c": "gaussian_noise,shot_noise", "laion_c": "mosaic,vertical_lines"}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def git_commit():
    return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip()


def compute_pids():
    out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], capture_output=True, text=True).stdout
    return [ln.strip() for ln in out.splitlines() if ln.strip()]


def wait_idle(max_wait_s=3600):
    t0 = time.time()
    while compute_pids():
        if time.time() - t0 > max_wait_s:
            return None
        time.sleep(30)
    w = time.time() - t0
    return "idle" if w < 1 else f"idle after waiting {w:.0f}s"


class Sampler:
    def __init__(self):
        self.peak = {}
        self.p = subprocess.Popen(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits",
                                   "-lms", "50"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        self.t = threading.Thread(target=self.read, daemon=True); self.t.start()

    def read(self):
        for ln in self.p.stdout:
            parts = [x.strip() for x in ln.split(",")]
            if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
                self.peak[parts[0]] = max(self.peak.get(parts[0], 0), int(parts[1]))

    def stop(self):
        time.sleep(0.3)
        self.p.terminate(); self.p.wait()


def native_cmd(m, bench, d, gc=False):
    if bench == "imagenet_c":
        cfg = REPO / "imagenet/cfgs" / f"ood_{m}.yaml"; extra = ["CORRUPTION.ID_BENCHMARK", "imagenet_c"]
    else:
        cfg = RN.laion_cfg(m, "textures", BASE / "_tmp_cfg" / f"sev3_{m}_textures.yaml")
        extra = ["CORRUPTION.DATASET", "imagenet", "CORRUPTION.ID_BENCHMARK", "laion_c"]
    extra += ["CORRUPTION.TYPE", str(TYPES[bench].split(","))]
    gcp = [str(REPO / "research_integration/port_5080/baselines18/gc_run.py")] if gc else []
    cmd = [sys.executable, "-B", *gcp, str(REPO / "research_integration/port_5080/baselines18/eff_native.py"), "--cfg", str(cfg),
           "--data_dir", DATA, "RNG_SEED", "1", *extra, "CORRUPTION.OOD_DATASET", "textures",
           "CORRUPTION.NUM_OOD_SAMPLES", "5000", "CORRUPTION.NUM_EX", "5000", "TEST.BATCH_SIZE", "64",
           "OPTIM.DOCO_BETA", "0.5", "OPTIM.DOCO_PROMPT_NUM", "8", "SAVE_DIR", str(d)]
    h = hashlib.sha256((sha(cfg) + " ".join(cmd[2:]).replace(str(d), "<d>")).encode()).hexdigest()[:16]
    return cmd, REPO / "imagenet", dict(os.environ, K2P_OUT=str(d)), h


def ours_cmd(row, bench, rep, d):
    cfg = OURS[row]
    if cfg == "DINO_ALONE":
        cmd = [sys.executable, "-B", "-m", "research_integration.port_5080.baselines18.dino_alone", "--bench", bench, "--out", str(d)]
        src = REPO / "research_integration/port_5080/baselines18/dino_alone.py"
    else:
        tag = f"b18_eff_{'inc' if bench == 'imagenet_c' else 'lai'}_r{rep}_{cfg}"
        cmd = [sys.executable, "-B", "-m", "research_integration.port_5080.baselines18.eff_ours", "--bench", bench, "--cfg", cfg,
               "--tag", tag]
        src = REPO / "research_integration/port_5080/baselines18/eff_ours.py"
    h = hashlib.sha256((sha(src) + sha(REPO / "research_integration/port_5080/online/pace_online.py") + cfg).encode()).hexdigest()[:16]
    return cmd, REPO, dict(os.environ), h


def ours_result(row, bench, rep, d, stdout):
    for ln in reversed(stdout.splitlines()):
        if ln.startswith("EFF18 "):
            return json.loads(ln[6:])
    return None


def done_rows():
    if not CSV.is_file():
        return set()
    with CSV.open() as f:
        return {(r["row"], r["bench"], r["repeat"]) for r in csv.DictReader(f) if r["status"] == "OK"}


def oom_rows():
    if not CSV.is_file():
        return set()
    with CSV.open() as f:
        return {(r["row"], r["bench"], r["repeat"]) for r in csv.DictReader(f) if r["status"] == "OOM"}


def append(rec):
    new = not CSV.is_file()
    with CSV.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS, lineterminator="\n")
        if new:
            w.writeheader()
        w.writerow({k: rec.get(k, "") for k in COLS})


def measure(row, bench, rep, order, commit):
    native = row in NATIVE or row in GC_ROWS
    d = BASE / "eff" / bench / row.replace(" ", "_").replace("/", "_").replace("+", "p") / f"r{rep}"
    if d.exists():
        f = BASE / "failures" / f"eff_{bench}_{d.parent.name}_r{rep}_{time.strftime('%Y%m%d_%H%M%S')}"
        f.parent.mkdir(parents=True, exist_ok=True); shutil.move(str(d), str(f))
    d.mkdir(parents=True)
    if row in GC_ROWS:
        cmd, cwd, env, h = native_cmd(GC_ROWS[row], bench, d, gc=True)
    else:
        cmd, cwd, env, h = native_cmd(row, bench, d) if native else ours_cmd(row, bench, rep, d)
    if not native and "--tag" in cmd:  # a leftover harness run dir of this tag (failed attempt) -> DOCO_SM/failures
        w = Path(os.environ["VRDD_WORK_ROOT"]) if bench == "imagenet_c" else Path(os.environ["VRDD_5080_ROOT"]) / "work_laion"
        t = w / "DOCO_SM" / "runs" / cmd[cmd.index("--tag") + 1]
        if t.exists():
            f = w / "DOCO_SM" / "failures" / f"{t.name}_{time.strftime('%Y%m%d_%H%M%S')}"
            f.parent.mkdir(parents=True, exist_ok=True); shutil.move(str(t), str(f))
    env.pop("SSLKEYLOGFILE", None)
    idle = wait_idle()
    if idle is None:
        return {"status": "GPU busy > 1 h"}
    s = Sampler()
    with open(d / "stdout.log", "w") as fo:
        p = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=fo, stderr=subprocess.STDOUT)
        rc = p.wait()
    s.stop()
    log = (d / "stdout.log").read_text(errors="ignore")
    rec = {"row": row, "method": GC_ROWS.get(row, row), "bench": bench, "repeat": rep, "order": order, "gpu_idle_check": idle,
           "git_commit": commit, "config_hash": h, "nvml_peak_mib": s.peak.get(str(p.pid), "")}
    if native:
        r = json.loads((d / "eff18.json").read_text()) if (rc == 0 and (d / "eff18.json").is_file()) else None
        if r and len(r["domains"]) == 2 and r["n_timed"] == 2:
            dd = r["domains"][1]
            rec.update({"s_domain01": round(dd["s"], 3), "ms_img": round(dd["ms_img"], 4)})
    else:
        r = ours_result(row, bench, rep, d, log) if rc == 0 else None
        if r:
            (d / "eff18.json").write_text(json.dumps(r, indent=1))
            rec.update({"s_domain01": round(r["s_domain01"], 3), "ms_img": round(r["ms_img"], 4)})
    if r:
        rec.update({"torch_alloc_peak_mib": int(round(r["torch_alloc_peak_mib"])),
                    "torch_reserved_peak_mib": int(round(r["torch_reserved_peak_mib"])),
                    "status": "OK" if rec["nvml_peak_mib"] != "" else "NO_NVML"})
    else:
        rec["status"] = "OOM" if "out of memory" in log.lower() else f"FAIL rc={rc}"
    (d / "row.json").write_text(json.dumps(rec, indent=1))
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--one-rep", default="", help="rows measured once (> 20 min per domain)")
    ap.add_argument("--rows", default="")
    ap.add_argument("--benches", default="imagenet_c,laion_c")
    a = ap.parse_args()
    rows = [r for r in NATIVE + list(GC_ROWS) + list(OURS) if r not in BLOCKED]
    if a.rows:
        rows = [r for r in rows if r in a.rows.split(",")]
    one = set(a.one_rep.split(",")) - {""}
    commit = git_commit()
    for rep in range(1, a.reps + 1):
        k = (rep - 1) * len(rows) // 3
        order = rows[k:] + rows[:k]
        for bench in a.benches.split(","):
            for i, row in enumerate(order):
                if rep > 1 and (row in one or row in GC_ROWS.values()):  # plain cotta: OOM, recorded once
                    continue
                if (row, bench, str(rep)) in done_rows() or (row in GC_ROWS.values() and (row, bench, "1") in oom_rows()):
                    continue
                rec = measure(row, bench, rep, i, commit)
                if rec.get("status") == "OOM":  # spurious OOM: retry once
                    rec = measure(row, bench, rep, i, commit)
                append(rec)
                print(time.strftime("%F %T"), json.dumps(rec), flush=True)
    for m, why in BLOCKED.items():
        print("BLOCKED", m, why, flush=True)
    print("EFF18 DONE", flush=True)


if __name__ == "__main__":
    main()
