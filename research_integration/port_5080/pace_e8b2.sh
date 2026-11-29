#!/usr/bin/env bash
# E8 B2 (TRIADE budget-limited, matched wall clock; frozen_config.yaml E8 B2_rate written before this runs): IN-C seed 1,
# 6 streams, arms PO_LR_B2C (class) + PO_LR_B2S_ALL (score), main work root (as B1). Resume-safe; one GPU job of ours; shares
# the GPU only while the total stays < 14 GiB (accuracy only; timing of shared runs not used), never touches other jobs.
set -uo pipefail
: "${VRDD_5080_ROOT:?source research_integration/port_5080/env_5080.sh first}"
L=research_integration/port_5080/logs; T=$L/pace_e8b2.txt
say() { echo "$(date '+%F %T') $*" | tee -a "$T"; }
OWN_PEAK_MIB=6500; LIMIT_MIB=14336
wait_gpu() {
  while :; do
    local used; used=$(nvidia-smi --query-compute-apps=used_memory --format=csv,noheader,nounits | awk '{s+=$1} END {print s+0}')
    [ "$used" -eq 0 ] && return 0
    if [ $((used + OWN_PEAK_MIB)) -lt "$LIMIT_MIB" ]; then say "GPU SHARED (${used} MiB used by others; timing not used)"; return 0; fi
    sleep 300
  done
}
say "E8B2 start"
for st in places365 textures inaturalist sun ssb_hard ninco; do
  for arm in PO_LR_B2C PO_LR_B2S_ALL; do
    for i in $(seq 0 14); do
      ls "$VRDD_WORK_ROOT"/DOCO_SM/runs/main/$st/$arm/$(printf %02d $i)_*/COMPLETE.json >/dev/null 2>&1 && continue
      wait_gpu
      python -B -m research_integration.port_5080.pace_final.run_sm_e8b2 --stream $st --run $arm --domain-index $i \
        > $L/e8b2_${st}_${arm}_$(printf %02d $i).log 2>&1 \
        || { say "BLOCKED $st $arm $i"; tail -3 $L/e8b2_${st}_${arm}_$(printf %02d $i).log | tee -a "$T"; exit 1; }
    done
    say "DONE $st $arm"
  done
done
say "E8B2 GPU COMPLETE"
