#!/usr/bin/env bash
# PROTOCOL_SM12_MLLATE screen on the 5080: gate T3, then PO_LR_MLL3 and PO_LR_MLL2, Places365 seed 1 (one GPU job at a
# time), then verdict (sm12_analyze, CPU).
#   nohup bash research_integration/port_5080/sm12_screen.sh > research_integration/port_5080/logs/sm12_screen.out 2>&1 &
set -euo pipefail
: "${VRDD_WORK_ROOT:?source env_5080.sh first}"
L=research_integration/port_5080/logs; mkdir -p "$L"; T=$L/sm12_chain.txt
# gate T3: per-layer source statistics identical to the 3060 file used by the unit test
SRC="$VRDD_WORK_ROOT/DOCO_SM/src_stats_ml.pt"
WANT=2fb04f78cf31a8c5822e6608c61076220d659a3891025403f504b6a3487c726e
GOT=$(sha256sum "$SRC" | cut -d' ' -f1)
if [ "$GOT" != "$WANT" ]; then echo "$(date +%T) BLOCKED T3 src_stats_ml.pt sha256 $GOT != $WANT" | tee -a "$T"; exit 1; fi
echo "$(date +%T) T3 PASS src_stats_ml.pt $GOT" | tee -a "$T"
while nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q .; do echo "$(date +%T) GPU busy, waiting" >> "$T"; sleep 300; done
for arm in PO_LR_MLL3 PO_LR_MLL2; do
  echo "$(date +%T) START $arm" | tee -a "$T"
  VRDD_HARNESS=run_sm12 bash research_integration/port_5080/run_stream_linux.sh places365 "$arm" 1 main \
    || { echo "$(date +%T) FAILED $arm" | tee -a "$T"; exit 1; }
  echo "$(date +%T) DONE $arm" | tee -a "$T"
done
python -B -m research_integration.strong_method.sm12_analyze --out research_integration/strong_method/SM12_REPORT.json | tee -a "$T"
echo "$(date +%T) SM12 COMPLETE" | tee -a "$T"
