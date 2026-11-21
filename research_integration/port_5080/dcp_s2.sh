#!/usr/bin/env bash
# DCP smoke S2 (AUDIT_DCP.md section 7): Places365 domains 0-1, lr_U 1e-4 and 1e-3, then shuffled tokens at the chosen lr.
set -euo pipefail
: "${VRDD_WORK_ROOT:?source env_5080.sh first}"
grep -q '"PASS": true' research_integration/dual_backbone/DCP_S1_REPORT.txt || { echo "S1 not passed: refuse"; exit 1; }
export VRDD_HARNESS=run_dcp
for arm in PO_LR_DCP4 PO_LR_DCP3; do bash research_integration/port_5080/run_stream_linux.sh places365 $arm 1 main 0 1; done
ch=$(python -B -m research_integration.dual_backbone.dcp_analyze s2-choose | tail -1)
bash research_integration/port_5080/run_stream_linux.sh places365 PO_LR_DCPS$ch 1 main 0 1
python -B -m research_integration.dual_backbone.dcp_analyze s2 | tee research_integration/dual_backbone/DCP_S2_REPORT.txt
if grep -q '"GO_full_dev": true' research_integration/dual_backbone/DCP_S2_REPORT.txt; then
  python -B -m research_integration.dual_backbone.dcp_analyze s2-report | tee research_integration/dual_backbone/DCP_S2_FULL_REPORT.txt
  echo "S2 GO (full dev NOT started: needs separate approval)"
else
  echo "S2 NO-GO: stop (no further tuning)"
fi
