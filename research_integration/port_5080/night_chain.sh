#!/usr/bin/env bash
# Unattended 5080 night chain (user-authorised 2026-11-21): DCP S1 -> S2 -> (only if S2 GO) DCP full dev with controls ->
# closed-set seed 1 -> F1. One GPU job at a time; frozen gates decide; no tuning; nothing is deleted.
set -uo pipefail
: "${VRDD_WORK_ROOT:?source env_5080.sh first}"
case "$VRDD_WORK_ROOT" in /mnt/data_recovery*) echo "VRDD_WORK_ROOT is on the read-only SSD: refuse"; exit 1;; esac
touch "$VRDD_WORK_ROOT/.rw_check" && rm "$VRDD_WORK_ROOT/.rw_check" || { echo "VRDD_WORK_ROOT not writable: refuse"; exit 1; }
L=research_integration/port_5080/logs; mkdir -p "$L"; S=$L/night_summary.txt
say() { echo "$(date '+%F %T') $*" | tee -a "$S"; }
say "night chain start"
while pgrep -f "f1_extract|run_sm_closed|closed_source|build_p1|run_sm_linux|db1_e4_knn|stage0_infer" >/dev/null \
      || [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; do sleep 60; done
say "GPU free"

# ---- DCP S1 / S2 (frozen gates in dcp_analyze.py) ----
dcp_go=0
if bash research_integration/port_5080/dcp_s1.sh >> "$L/dcp_s1.txt" 2>&1; then
  say "DCP S1 PASS"
  bash research_integration/port_5080/dcp_s2.sh >> "$L/dcp_s2.txt" 2>&1
  if grep -q '"GO_full_dev": true' research_integration/dual_backbone/DCP_S2_REPORT.txt 2>/dev/null; then dcp_go=1; say "DCP S2 GO"; else say "DCP S2 NO-GO (stop DCP)"; fi
else
  say "DCP S1 FAILED (stop DCP; see $L/dcp_s1.txt)"
fi

# ---- DCP full dev (only after S2 GO): chosen lr, paired / shuffled / CLS-only / DOCO_DCP, both dev streams ----
if [ "$dcp_go" = 1 ]; then
  ch=$(python -B -m research_integration.dual_backbone.dcp_analyze s2-choose | tail -1)
  say "DCP full dev start, lr suffix $ch"
  for arm in PO_LR_DCP$ch PO_LR_DCPS$ch PO_LR_DCPC$ch A0_DCP$ch; do
    for st in places365 ssb_hard; do
      if VRDD_HARNESS=run_dcp bash research_integration/port_5080/run_stream_linux.sh $st $arm 1 main >> "$L/dcp_full.txt" 2>&1; then
        say "DCP full $arm $st COMPLETE"; else say "DCP full $arm $st FAILED (continuing with the next arm)"; fi
    done
  done
  python -B -m research_integration.dual_backbone.dcp_analyze full > research_integration/dual_backbone/DCP_FULL_REPORT.txt 2>&1
  say "DCP full analysis written: $(grep -o '"GO": [a-z]*' research_integration/dual_backbone/DCP_FULL_REPORT.txt | tail -1)"
fi

# ---- closed-set seed 1 (PROTOCOL_CLOSED.md, Amendment C1) ----
(
  export VRDD_P1_ROOT="$VRDD_WORK_ROOT/P1CLOSED/P1"; export VRDD_WORK_ROOT="${VRDD_5080_ROOT:?set VRDD_5080_ROOT in env_5080.sh}/work_closed"
  B="$VRDD_WORK_ROOT/DOCO_SM/runs/main/places365/A0/00_gaussian_noise"
  if [ -d "$B" ] && [ ! -f "$B/COMPLETE.json" ]; then
    mkdir -p "$VRDD_WORK_ROOT/DOCO_SM/runs/_blocked" && mv "$B" "$VRDD_WORK_ROOT/DOCO_SM/runs/_blocked/A0_00_config_identity_20261121"; fi
  bash research_integration/port_5080/run_stream_closed.sh places365 A0 1 main 0 0 || { echo "closed A0 parity gate FAILED"; exit 1; }
  if [ ! -f "$VRDD_WORK_ROOT/P1CLOSED_SOURCE/SOURCE_MANIFEST.json" ]; then   # resume-safe: skip a finished source run
    python -B -m research_integration.port_5080.closed_source --output-root "$VRDD_WORK_ROOT/P1CLOSED_SOURCE" || exit 1; fi
  for arm in A0_ALL PO_LR PO_LR_ALL; do bash research_integration/port_5080/run_stream_closed.sh places365 $arm 1 main || exit 1; done
) >> "$L/closed_seed1_chain.txt" 2>&1 && say "closed-set seed 1 COMPLETE" || say "closed-set seed 1 FAILED/STOPPED (see $L/closed_seed1_chain.txt)"

# ---- F1 (frozen feature probes, Amendment F1-A) ----
if python -B -m research_integration.dual_backbone.f1_extract --streams places365 ssb_hard >> "$L/f1_extract.txt" 2>&1; then
  say "F1 extraction COMPLETE"
  CUDA_VISIBLE_DEVICES= nice -n 10 python -B -m research_integration.dual_backbone.f1_probe --streams places365 ssb_hard \
    > research_integration/dual_backbone/DB1_F1_REPORT.txt 2>&1 && say "F1 probes COMPLETE" || say "F1 probes FAILED"
else
  say "F1 extraction FAILED (see $L/f1_extract.txt)"
fi
say "night chain end"
