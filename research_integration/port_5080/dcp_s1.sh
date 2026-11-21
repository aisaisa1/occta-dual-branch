#!/usr/bin/env bash
# DCP smoke S1 (AUDIT_DCP.md section 7): read-out frozen on Places365 domain 0 must equal PO_LR bitwise; DINO path parity.
set -euo pipefail
: "${VRDD_WORK_ROOT:?source env_5080.sh first}"
export VRDD_HARNESS=run_dcp
bash research_integration/port_5080/run_stream_linux.sh places365 PO_LR_DCPF 1 main 0 0
python -B -m research_integration.dual_backbone.dcp_analyze s1 | tee research_integration/dual_backbone/DCP_S1_REPORT.txt
grep -q '"PASS": true' research_integration/dual_backbone/DCP_S1_REPORT.txt || { echo "S1 FAILED: stop"; exit 1; }
echo "S1 PASS"
