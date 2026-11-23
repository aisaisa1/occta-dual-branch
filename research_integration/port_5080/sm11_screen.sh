#!/usr/bin/env bash
# PROTOCOL_SM11 screen on the 5080: PO_LR_LN3 then PO_LR_LN4, Places365 seed 1 (one GPU job at a time), then verdict.
#   nohup bash research_integration/port_5080/sm11_screen.sh > research_integration/port_5080/logs/sm11_screen.out 2>&1 &
set -euo pipefail
: "${VRDD_WORK_ROOT:?source env_5080.sh first}"
L=research_integration/port_5080/logs; mkdir -p "$L"; T=$L/sm11_chain.txt
while nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q .; do echo "$(date +%T) GPU busy, waiting" >> "$T"; sleep 300; done
for arm in PO_LR_LN3 PO_LR_LN4; do
  echo "$(date +%T) START $arm" | tee -a "$T"
  VRDD_HARNESS=run_sm11 bash research_integration/port_5080/run_stream_linux.sh places365 "$arm" 1 main \
    || { echo "$(date +%T) FAILED $arm" | tee -a "$T"; exit 1; }
  echo "$(date +%T) DONE $arm" | tee -a "$T"
done
python -B -m research_integration.strong_method.sm11_analyze --p1-root "$VRDD_P1_ROOT" \
  --runs-root "$VRDD_WORK_ROOT/DOCO_SM/runs" --out research_integration/strong_method/SM11_REPORT.json | tee -a "$T"
echo "$(date +%T) SM11 COMPLETE" | tee -a "$T"
