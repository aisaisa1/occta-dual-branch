#!/usr/bin/env bash
# Part 4 on the 5080 (PART4_5080_PROMPT.md; spec PILOT_PACE_ABL.md A2 + amendment A2-1): optimizer persistence x refine lr.
# One GPU job of ours at a time; may share with other users' jobs (< 14 GiB total); never kills other processes; resume-safe; stops at the first failed gate.
#   nohup bash research_integration/port_5080/lrf_chain.sh dev  > research_integration/port_5080/logs/lrf_dev.out 2>&1 &   # gates 1-3 + Tahap 2
#   bash research_integration/port_5080/lrf_chain.sh select                                                                # CPU: LRF_SELECT.json
#   nohup bash research_integration/port_5080/lrf_chain.sh test > research_integration/port_5080/logs/lrf_test.out 2>&1 &   # Tahap 3 + gate 4
#   bash research_integration/port_5080/lrf_chain.sh tables                                                                # CPU: Tahap 4
set -euo pipefail
stage=$1
: "${VRDD_WORK_ROOT:?source research_integration/port_5080/env_5080.sh first}"; : "${VRDD_P1_ROOT:?}"
case "$VRDD_WORK_ROOT" in /mnt/data_recovery*) echo "work root on the read-only SSD: refuse"; exit 1;; esac
RUNS="$VRDD_WORK_ROOT/DOCO_SM/runs"
L=research_integration/port_5080/logs; mkdir -p "$L"; T=$L/lrf_chain.txt
SEL=research_integration/strong_method/LRF_SELECT.json
TEST_ST="textures inaturalist sun ssb_hard ninco"
say() { echo "$(date '+%F %T') $*" | tee -a "$T"; }
# GPU sharing (user decision 2026-11-25): accuracy runs may share the GPU with other users' jobs if the total stays < 14 GiB
# (our peak ~6 GiB: start only while the others use <= 7.5 GiB). Never touch other jobs. Shared-GPU timing is not used for cost.
OWN_PEAK_MIB=6500; LIMIT_MIB=14336
wait_gpu() {
  while :; do
    local used; used=$(nvidia-smi --query-compute-apps=used_memory --format=csv,noheader,nounits | awk '{s+=$1} END {print s+0}')
    if [ "$used" -eq 0 ]; then return 0; fi
    if [ $((used + OWN_PEAK_MIB)) -lt "$LIMIT_MIB" ]; then
      say "GPU SHARED with $(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader | tr '\n' ';') (${used} MiB used by others; timing of this run not used for cost tables)"
      return 0
    fi
    echo "$(date +%T) GPU busy (${used} MiB by others), waiting" >> "$T"; sleep 300
  done
}
move() {  # tag stream arm dest-subdir : move a whole arm directory out of the way (never delete)
  local src="$RUNS/$1/$2/$3"; [ -d "$src" ] || return 0
  mkdir -p "$RUNS/$4"; mv "$src" "$RUNS/$4/$1_$2_$3_$(date +%Y%m%d%H%M%S)"; say "moved $src -> $RUNS/$4/"
}
arm_stream() {  # stream arm seed tag [first last]
  VRDD_HARNESS=run_lrf bash research_integration/port_5080/run_stream_linux.sh "$@"
}
# batch-0 (domain 0, bootstrap) of a run vs the reference of the same seed: P1 cache (seed 1) or A0 (seeds 2-3)
batch0_gate() {  # stream arm seed tag
  python - "$RUNS" "$VRDD_P1_ROOT" "$@" <<'EOF'
import json, sys
from pathlib import Path
import numpy as np
runs, p1, st, arm, seed, tag = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4], int(sys.argv[5]), sys.argv[6]
d = next((runs / tag / st / arm).glob("00_*"))
z = np.load(d / "outputs.npz")
if seed == 1:
    r = np.load(next((p1 / st / "domains").glob("00_*")) / "samples.npz"); ref_l, ref_m = r["logits"][:64], r["native_routing_mask"].astype(bool)[:64]
else:
    r = np.load(next((runs / tag / st / "A0").glob("00_*")) / "outputs.npz"); ref_l, ref_m = r["logits"][:64], r["used"][:64]
ok = bool(np.array_equal(z["logits"][:64], ref_l.astype(z["logits"].dtype)) and np.array_equal(z["used"][:64], ref_m))
print("BATCH0", json.dumps({"stream": st, "arm": arm, "seed": seed, "ref": "P1 cache" if seed == 1 else "A0", "equal": ok}))
sys.exit(0 if ok else 1)
EOF
}
case "$stage" in
  dev)
    wait_gpu; say "GPU start (dev)"
    # ---- Gate 1: RS10 domain 0 == P1 cache on every batch (run_sm8 A0 gates; raises GateFailure otherwise)
    if [ ! -f "$L/lrf_gate1.json" ]; then
      move main places365 RS10 _blocked_rw
      wait_gpu; arm_stream places365 RS10 1 main 0 0 || { say "GATE1 FAIL (RS10 harness)"; move main places365 RS10 _blocked_rw; exit 1; }
      python - "$RUNS" <<'EOF' | tee "$L/lrf_gate1.json" | tee -a "$T"
import json, sys
from pathlib import Path
d = next((Path(sys.argv[1]) / "main/places365/RS10").glob("00_*"))
s, c = json.load(open(d / "run_state.json")), json.load(open(d / "COMPLETE.json"))
e3 = sum(1 for _ in open(d / "e3_steps.csv")) - 1 if (d / "e3_steps.csv").is_file() else 0
print(json.dumps({"gate1_pass": s["status"] == "COMPLETE" and bool(c["complete"]) and bool(s["gates"].get("A0_boundary_equals_P1")) and e3 > 0,
                  "status": s["status"], "batches": s["gates"]["batches"], "A0_boundary_equals_P1": s["gates"].get("A0_boundary_equals_P1"),
                  "e3_logging_rows": e3}))
EOF
      python -c "import json,sys; sys.exit(0 if json.load(open('$L/lrf_gate1.json'))['gate1_pass'] else 1)" \
        || { say "GATE1 FAIL"; move main places365 RS10 _blocked_rw; exit 1; }
      move main places365 RS10 _gate_lrf; say "GATE1 PASS"
    fi
    # ---- Gate 2: PS65 domain 0 == stored PO_LR seed 1 (logits, mask, po_state.pt sha256)
    if [ ! -f "$L/lrf_gate2.json" ]; then
      move main places365 PS65 _blocked_rw
      wait_gpu; arm_stream places365 PS65 1 main 0 0 || { say "GATE2 FAIL (PS65 harness)"; move main places365 PS65 _blocked_rw; exit 1; }
      python - "$RUNS" <<'EOF' | tee "$L/lrf_gate2.json" | tee -a "$T"
import hashlib, json, sys
from pathlib import Path
import numpy as np
runs = Path(sys.argv[1]); a = next((runs / "main/places365/PS65").glob("00_*")); b = next((runs / "main/places365/PO_LR").glob("00_*"))
h = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
za, zb = np.load(a / "outputs.npz"), np.load(b / "outputs.npz")
r = {"logits_equal": bool(np.array_equal(za["logits"], zb["logits"])), "used_equal": bool(np.array_equal(za["used"], zb["used"])),
     "po_state_sha256_equal": h(a / "po_state.pt") == h(b / "po_state.pt"),
     "complete": bool(json.load(open(a / "COMPLETE.json"))["complete"]),
     "e3_logging_active": (a / "e3_steps.csv").is_file() and sum(1 for _ in open(a / "e3_steps.csv")) > 1}
r["gate2_pass"] = all(r.values())
print(json.dumps(r))
EOF
      python -c "import json,sys; sys.exit(0 if json.load(open('$L/lrf_gate2.json'))['gate2_pass'] else 1)" \
        || { say "GATE2 FAIL"; move main places365 PS65 _blocked_rw; exit 1; }
      move main places365 PS65 _gate_lrf; say "GATE2 PASS"
    fi
    # ---- Tahap 2 dev grid; Gate 3 = batch 0 of every new arm == P1 cache (harness gate at index 0, b 0; re-checked here)
    for arm in RS20 RS40 RS65 RS80 RS100 PS10 PS20 PS40 PS80 PS100; do  # amendment A2-2 grid; RS10 = P1 cache, PS65 = PO_LR
      wait_gpu; say "START dev $arm"
      arm_stream places365 "$arm" 1 main || { say "FAILED dev $arm"; exit 1; }
      batch0_gate places365 "$arm" 1 main | tee -a "$T" || { say "GATE3 FAIL $arm"; exit 1; }
      say "DONE dev $arm (GATE3 PASS)"
    done
    say "DEV COMPLETE" ;;
  select)
    python -B -m research_integration.strong_method.lrf_select --p1-root "$VRDD_P1_ROOT" --runs-root "$RUNS" --out "$SEL" | tee -a "$T" ;;
  test)
    [ -f "$SEL" ] || { echo "no $SEL (run select first)"; exit 1; }
    wait_gpu; say "GPU start (test)"
    for arm in $(python -c "import json; s=json.load(open('$SEL')); print(' '.join(a for a in (s['arm_reset'], s['arm_persistent']) if a not in ('RS10','PS65')))"); do
      for st in $TEST_ST; do
        for sd in 1 2 3; do
          tag=main; [ "$sd" = 1 ] || tag=seed$sd
          wait_gpu; say "START test $arm $st s$sd"
          arm_stream "$st" "$arm" "$sd" "$tag" || { say "FAILED test $arm $st s$sd"; exit 1; }
          batch0_gate "$st" "$arm" "$sd" "$tag" | tee -a "$T" || { say "GATE4 FAIL $arm $st s$sd"; exit 1; }
        done
      done
      say "DONE test $arm (GATE4 PASS)"
    done
    say "TEST COMPLETE" ;;
  tables)
    PYTHONIOENCODING=utf-8 python -B -m research_integration.port_5080.tables_part4 > research_integration/port_5080/TABLES_PART4_5080.md
    tail -50 research_integration/port_5080/TABLES_PART4_5080.md ;;
  *) echo "unknown stage $stage"; exit 2 ;;
esac
