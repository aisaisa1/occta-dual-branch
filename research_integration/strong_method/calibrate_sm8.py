"""PROTOCOL_SM8 step-size calibration: eta_s* = 0.01 * 7.84 / median(saved_step_norm, batches 1..19) of the sm8cal smoke."""
import csv, json, math, statistics, sys
from pathlib import Path
d = Path("E:/DOCO_SM/runs/sm8cal/places365/PS_LR/00_gaussian_noise")
rows = list(csv.DictReader(open(d / "batches.csv", encoding="utf-8")))
steps = [float(r["saved_step_norm"]) for r in rows if r["batch"] not in ("0",) and r["saved_step_norm"] not in ("", None)]
if len(steps) < 15 or not all(math.isfinite(s) and s > 0 for s in steps):
    print("CALIBRATION FAILED", steps); sys.exit(1)
med = statistics.median(steps); target = 0.1 * math.sqrt(6144); eta = 0.01 * target / med
out = Path(__file__).resolve().parent / "logs" / "sm8_calibration.json"
if out.exists():
    print("calibration already frozen:", out.read_text()); sys.exit(0)
out.write_text(json.dumps({"eta_s": eta, "eta_cal": 0.01, "median_step_at_eta_cal": med, "target_step": target, "n_batches": len(steps),
                           "steps": steps}, indent=1))
print("eta_s", eta, "median", med)
