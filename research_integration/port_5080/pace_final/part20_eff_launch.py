"""PART 20 X9 (amendment A20-eff): PART 18 efficiency rows re-measured with 1 BLAS/OpenMP thread for every row.
Imports baselines18/eff_launch.py unchanged; only the output roots and the harness tags of our rows are new (prefix p20eff)
so that no PART 18 run dir is touched. Thread env must be exported by the caller (checked here).
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -B research_integration/port_5080/pace_final/part20_eff_launch.py
"""
import os
import sys
from pathlib import Path

for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    if os.environ.get(v) != "1":
        raise SystemExit(f"{v} must be 1 (A20-eff)")
REPO = Path(__file__).resolve().parents[3]
os.environ["K2P_ROOT"] = str(Path(os.environ["VRDD_5080_ROOT"]) / "PART20_EFF")
os.environ["EFF18_CSV"] = str(REPO / "research_integration/port_5080/PACE_FINAL/25_efficiency_rerun/efficiency_runs_blas1.csv")
sys.path.insert(0, str(REPO / "research_integration/port_5080/baselines18"))
import eff_launch as EL  # noqa: E402

_ours = EL.ours_cmd


def ours_cmd(row, bench, rep, d):
    cmd, cwd, env, h = _ours(row, bench, rep, d)
    if "--tag" in cmd:
        i = cmd.index("--tag") + 1
        cmd[i] = cmd[i].replace("b18_eff_", "p20eff_")
    return cmd, cwd, env, h


EL.ours_cmd = ours_cmd
if __name__ == "__main__":
    sys.argv = [sys.argv[0], "--reps", "3", "--rows", "tent,DOCO+P1,PACE w/o DINOv2,DOCO+DINOv2,PACE"]
    EL.main()
