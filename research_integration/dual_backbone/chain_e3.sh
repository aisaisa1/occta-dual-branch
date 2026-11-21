#!/usr/bin/env bash
# 5080 GPU chain for PROTOCOL_DB1_E3 (dev, seed 1), one job at a time. Run from the repo root after
# `source research_integration/port_5080/env_5080.sh`:
#   nohup bash research_integration/dual_backbone/chain_e3.sh > research_integration/dual_backbone/chain_e3.log 2>&1 &
set -uo pipefail
: "${VRDD_WORK_ROOT:?source env_5080.sh first}"
export DB0_OUT="${DB0_OUT:-/media/aisya/Data/DOCO_5080/DB0}"
export DB1_CAND_ROOT="${DB1_CAND_ROOT:-$DB0_OUT/dinov2_l14_lc}"
L=research_integration/dual_backbone/chain_e3.txt
say(){ echo "$(date +%F' '%T) $*" | tee -a "$L"; }
busy(){ pgrep -f "db1_e4_knn extract|run_sm_linux|build_p1|run_cifar|stage0_infer" >/dev/null; }
say "E3 chain start: waiting for a free GPU (E4 extraction, other harness jobs)"
while busy; do sleep 30; done
for arm in PO_LR_XD10 PO_LR_XD05; do
  for st in places365 ssb_hard; do
    say "E3 $arm $st seed 1 start"
    VRDD_HARNESS=run_xd bash research_integration/port_5080/run_stream_linux.sh "$st" "$arm" 1 main \
      || { say "E3 $arm $st FAILED"; exit 1; }
    say "E3 $arm $st done"
  done
done
CUDA_VISIBLE_DEVICES= python -B -m research_integration.dual_backbone.db1_e3_analyze --streams places365 ssb_hard \
  > research_integration/dual_backbone/DB1_E3_REPORT.txt 2>&1
say "E3 chain done -> research_integration/dual_backbone/DB1_E3_REPORT.txt"
