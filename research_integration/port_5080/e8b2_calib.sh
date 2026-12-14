#!/usr/bin/env bash
# E8 B2 idle-GPU calibration (frozen_config.yaml E8 B2 / timing): places365 seed 1, domains 0 and 1, arms PO_LR, PO_LR_ALL
# (full refine) and PO_LR_B2N, PO_LR_B2N_ALL (never refine after the bootstrap), interleaved, separate work root. A run is
# valid only if no other compute process is on the GPU before and after it (else it is moved to runs/_blocked_rw and redone).
set -uo pipefail
: "${VRDD_5080_ROOT:?source research_integration/port_5080/env_5080.sh first}"
L=research_integration/port_5080/logs; T=$L/e8b2_calib.txt; W=$VRDD_5080_ROOT/PACE_FINAL_EXPERIMENTS/08_efficiency/work_b2cal
say() { echo "$(date '+%F %T') $*" | tee -a "$T"; }
busy() { [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; }
say "CALIB start"
for d in 0 1; do
  for arm in PO_LR PO_LR_B2N PO_LR_ALL PO_LR_B2N_ALL; do
    out=$W/DOCO_SM/runs/main/places365/$arm
    while :; do
      ls "$out"/$(printf %02d $d)_*/COMPLETE.json >/dev/null 2>&1 && break
      while busy; do sleep 120; done
      VRDD_WORK_ROOT=$W python -B -m research_integration.port_5080.pace_final.run_sm_e8b2 --stream places365 --run $arm --domain-index $d \
        > $L/e8b2_calib_${arm}_$d.log 2>&1 || { say "BLOCKED $arm $d"; tail -3 $L/e8b2_calib_${arm}_$d.log | tee -a "$T"; exit 1; }
      if busy; then
        dst=$VRDD_5080_ROOT/runs/_blocked_rw/e8b2_calib_$(date +%s); mkdir -p "$dst"; mv "$out"/$(printf %02d $d)_* "$dst"/
        say "SHARED during $arm $d: moved to $dst, redo"; continue
      fi
      say "DONE $arm $d $(grep -o '"runtime_s": [0-9.]*' $L/e8b2_calib_${arm}_$d.log | tail -1)"
      break
    done
  done
done
say "CALIB COMPLETE"
