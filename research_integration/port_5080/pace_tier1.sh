#!/usr/bin/env bash
# PACE final GPU tier 1 after the E3 dev grid (PART5 section 5.3; frozen_config.yaml). Resume-safe; one GPU job of ours at a
# time; shares the GPU with other users' jobs only while total < 14 GiB (lrf_chain.sh wait rule); never touches other jobs.
#   nohup bash research_integration/port_5080/pace_tier1.sh > research_integration/port_5080/logs/pace_tier1.out 2>&1 &
# Steps: (1) wait for DEV COMPLETE of lrf_chain.sh dev; (2) E3 selection -> LRF_SELECT.json, commit + push BEFORE the test;
# (3) E3 test (lrf_chain.sh test, Gate 4); (4) M0 Source-only inference IN-C + LAION-C; (5) E8 B1 TRIADE budget-limited arms.
set -euo pipefail
: "${VRDD_WORK_ROOT:?source research_integration/port_5080/env_5080.sh first}"
L=research_integration/port_5080/logs; T=$L/pace_tier1.txt
say() { echo "$(date '+%F %T') $*" | tee -a "$T"; }
OWN_PEAK_MIB=6500; LIMIT_MIB=14336
wait_gpu() {
  while :; do
    local used; used=$(nvidia-smi --query-compute-apps=used_memory --format=csv,noheader,nounits | awk '{s+=$1} END {print s+0}')
    [ "$used" -eq 0 ] && return 0
    if [ $((used + OWN_PEAK_MIB)) -lt "$LIMIT_MIB" ]; then say "GPU SHARED (${used} MiB used by others; timing not used for cost)"; return 0; fi
    sleep 300
  done
}
until grep -q "DEV COMPLETE" "$L/lrf_chain.txt"; do
  if ! pgrep -f "lrf_chain.sh dev" >/dev/null; then grep -q "DEV COMPLETE" "$L/lrf_chain.txt" || { say "lrf dev chain ended without DEV COMPLETE: stop"; exit 1; }; fi
  sleep 300
done
SEL=research_integration/strong_method/LRF_SELECT.json
if [ ! -f "$SEL" ]; then
  bash research_integration/port_5080/lrf_chain.sh select | tee -a "$T"
  python -c "import json; s=json.load(open('$SEL')); n=sum(a not in ('RS10','PS65') for a in (s['arm_reset'], s['arm_persistent'])); print('E3 TEST ESTIMATE', s['arm_reset'], s['arm_persistent'], 'new arm-streams', 15*n)" | tee -a "$T"
  git add "$SEL"
  git add -f "$L/lrf_chain.txt" "$L/lrf_gate1.json" "$L/lrf_gate2.json"
  git commit -q -m "E3 (A2-2) dev selection LRF_SELECT.json, committed before the E3 test (Gates 1-3 PASS)

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" && git push -q origin setup-5080 && say "LRF_SELECT committed + pushed"
fi
if ! grep -q "TEST COMPLETE" "$L/lrf_chain.txt"; then
  bash research_integration/port_5080/lrf_chain.sh test || { say "E3 TEST FAILED: stop"; exit 1; }
fi
say "E3 TEST COMPLETE"
for bn in imagenet_c laion_c; do
  wait_gpu; say "START M0 $bn"
  python -B -m research_integration.port_5080.pace_final.source_open --benchmark "$bn" > "$L/pace_m0_$bn.log" 2>&1 \
    || { say "FAILED M0 $bn"; tail -5 "$L/pace_m0_$bn.log" | tee -a "$T"; exit 1; }
  tail -1 "$L/pace_m0_$bn.log" | tee -a "$T"
done
for st in places365 textures inaturalist sun ssb_hard ninco; do
  for arm in PO_LR_B1E PO_LR_B1O_ALL; do
    wait_gpu; say "START E8B1 $st $arm"
    VRDD_HARNESS=run_e8 bash research_integration/port_5080/run_stream_linux.sh "$st" "$arm" 1 main \
      || { say "FAILED E8B1 $st $arm"; exit 1; }
  done
done
say "TIER1 GPU COMPLETE (E8 B2 BLOCKED until an idle-GPU calibration)"
