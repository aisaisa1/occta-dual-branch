#!/usr/bin/env bash
# 5080 GPU chain, one job at a time, started right after launching the SM10 screen (PROTOCOL_SM10 / PROTOCOL_DB0):
#   1. wait until SM10 (PO_LR_EG, Places365 seed 1) has all 15 domains COMPLETE and no harness python is running
#   2. DB0 stage-0 inference: 6 frozen models x {places365, ssb_hard}
#   3. SSB-Hard references for DB0: 5080 P1 cache (build_p1) + VRDD PO_LR and PO_LR_ALL seed 1
#   4. stage-0 analysis (CPU) -> $DB0_OUT/STAGE0_RESULTS.json
# Run from the repo root after `source research_integration/port_5080/env_5080.sh`:
#   nohup bash research_integration/dual_backbone/chain_after_sm10.sh > research_integration/dual_backbone/chain.log 2>&1 &
set -uo pipefail
: "${VRDD_WORK_ROOT:?source env_5080.sh first}"
export DB0_OUT="${DB0_OUT:-/media/aisya/Data/DOCO_5080/DB0}"
L=research_integration/dual_backbone/chain.txt
say(){ echo "$(date +%F' '%T) $*" | tee -a "$L"; }
busy(){ pgrep -f "run_sm_linux|build_p1|run_cifar|stage0_infer" >/dev/null; }

say "CHAIN start: waiting for SM10 PO_LR_EG places365 15/15"
until [ "$(ls "$VRDD_WORK_ROOT"/DOCO_SM/runs/main/places365/PO_LR_EG/*/COMPLETE.json 2>/dev/null | wc -l)" -ge 15 ]; do
  if grep -q "FAILED places365 PO_LR_EG" research_integration/port_5080/logs/pipeline.txt 2>/dev/null; then say "SM10 FAILED - chain stops"; exit 1; fi
  sleep 60
done
while busy; do sleep 20; done
say "SM10 complete"

say "DB0 inference start"
python -B -m research_integration.dual_backbone.stage0_infer --streams places365 ssb_hard > research_integration/dual_backbone/infer.log 2>&1 \
  || { say "DB0 inference FAILED (see infer.log)"; exit 1; }
say "DB0 inference done"

if [ ! -f "$VRDD_P1_ROOT/../P1_5080_MANIFEST_ssb_hard.json" ]; then
  say "build_p1 ssb_hard start"
  python -B -m research_integration.port_5080.build_p1 --stream ssb_hard --output-root "$(dirname "$VRDD_P1_ROOT")" \
    > research_integration/dual_backbone/build_p1_ssb_hard.log 2>&1 || { say "build_p1 ssb_hard FAILED"; exit 1; }
  say "build_p1 ssb_hard done"
fi
for arm in PO_LR PO_LR_ALL; do
  say "VRDD $arm ssb_hard seed 1 start"
  bash research_integration/port_5080/run_stream_linux.sh ssb_hard "$arm" 1 main || { say "VRDD $arm ssb_hard FAILED"; exit 1; }
done
say "SSB-Hard references done"

python -B -m research_integration.dual_backbone.stage0_analyze --streams places365 ssb_hard > research_integration/dual_backbone/STAGE0_REPORT.txt 2>&1
say "CHAIN done -> research_integration/dual_backbone/STAGE0_REPORT.txt and $DB0_OUT/STAGE0_RESULTS.json"
