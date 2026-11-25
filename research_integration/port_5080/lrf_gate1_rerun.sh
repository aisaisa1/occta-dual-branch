#!/usr/bin/env bash
# Provenance fix (user request 2026-11-25): re-run E3 Gate 1 (RS10, places365 seed 1, domain 0) with the final run_lrf.py so the
# recorded hash equals the one of Gate 2 and the dev grid. Waits for GATE2 PASS, stops OUR lrf_chain dev process (and an RS20
# domain run if it already started; its directory is moved to runs/_blocked_rw), re-runs Gate 1, then restarts the dev chain
# (gates skipped, resume-safe) and the tier-1 waiter. Other users' jobs are never touched.
set -uo pipefail
: "${VRDD_WORK_ROOT:?source env_5080.sh first}"
CHAIN_PID=$1; TIER1_PID=$2
L=research_integration/port_5080/logs; T=$L/lrf_chain.txt; RUNS="$VRDD_WORK_ROOT/DOCO_SM/runs"
say() { echo "$(date '+%F %T') $*" | tee -a "$T"; }
until grep -qE "GATE2 (PASS|FAIL)" "$T"; do sleep 1; done
grep -q "GATE2 FAIL" "$T" && { say "Gate 2 failed: Gate 1 re-run not started"; exit 1; }
kill_tree() { local p; for p in $(pgrep -P "$1"); do kill_tree "$p"; done; kill "$1" 2>/dev/null; }
kill_tree "$CHAIN_PID"; kill_tree "$TIER1_PID"; sleep 3
if [ -d "$RUNS/main/places365/RS20" ]; then
  mkdir -p "$RUNS/_blocked_rw"; mv "$RUNS/main/places365/RS20" "$RUNS/_blocked_rw/main_places365_RS20_stopped_for_gate1_rerun_$(date +%Y%m%d%H%M%S)"
  say "RS20 partial run (started after Gate 2) moved to _blocked_rw (stopped for the Gate 1 re-run)"
fi
say "GATE1 RERUN start (final run_lrf.py sha256 $(sha256sum research_integration/strong_method/run_lrf.py | cut -c1-64))"
VRDD_HARNESS=run_lrf bash research_integration/port_5080/run_stream_linux.sh places365 RS10 1 main 0 0 || { say "GATE1 RERUN FAIL (harness)"; exit 1; }
python - "$RUNS" <<'EOF' | tee "$L/lrf_gate1_rerun.json" | tee -a "$T"
import json, sys
from pathlib import Path
d = next((Path(sys.argv[1]) / "main/places365/RS10").glob("00_*"))
s, c = json.load(open(d / "run_state.json")), json.load(open(d / "COMPLETE.json"))
e3 = sum(1 for _ in open(d / "e3_steps.csv")) - 1
print(json.dumps({"gate1_rerun_pass": s["status"] == "COMPLETE" and bool(c["complete"]) and bool(s["gates"].get("A0_boundary_equals_P1")) and e3 > 0,
                  "status": s["status"], "batches": s["gates"]["batches"], "A0_boundary_equals_P1": s["gates"].get("A0_boundary_equals_P1"),
                  "e3_logging_rows": e3, "run_lrf_sha256": s["own_sha"]["run_lrf.py"]}))
EOF
python -c "import json,sys; sys.exit(0 if json.load(open('$L/lrf_gate1_rerun.json'))['gate1_rerun_pass'] else 1)" || { say "GATE1 RERUN FAIL"; exit 1; }
mkdir -p "$RUNS/_gate_lrf"; mv "$RUNS/main/places365/RS10" "$RUNS/_gate_lrf/main_places365_RS10_rerun_$(date +%Y%m%d%H%M%S)"
say "GATE1 RERUN PASS (moved to _gate_lrf)"
nohup bash research_integration/port_5080/lrf_chain.sh dev >> "$L/lrf_dev.out" 2>&1 &
echo "$!" > "$L/lrf_dev.pid"
sleep 5
nohup bash research_integration/port_5080/pace_tier1.sh >> "$L/pace_tier1.out" 2>&1 &
say "dev chain restarted (pid $(cat "$L/lrf_dev.pid")), tier-1 waiter restarted"
