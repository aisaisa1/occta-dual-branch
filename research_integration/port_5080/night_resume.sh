#!/usr/bin/env bash
# Resume the night chain after a reboot / crash (same user authorisation as night_chain.sh; no new experiments).
# 1. Report what finished. 2. Move (never delete) every domain directory without COMPLETE.json, and an incomplete closed-set
# source dir, to _interrupted_<timestamp>. 3. Re-run night_chain.sh: complete domains are skipped by run_stream_*.sh,
# S1/S2 analyses are recomputed from the saved runs, the closed-set source step is skipped if its manifest exists.
set -uo pipefail
: "${VRDD_WORK_ROOT:?source env_5080.sh first}"
L=research_integration/port_5080/logs; mkdir -p "$L"; S=$L/night_summary.txt
if pgrep -f "night_chain|run_sm_linux|run_sm_closed|closed_source|f1_extract" >/dev/null \
   || [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; then
  echo "a GPU job / chain is still running: nothing moved, not resumed"; exit 1; fi
ts=$(date +%Y%m%d_%H%M%S)
echo "$(date '+%F %T') RESUME after interruption ($ts)" | tee -a "$S"
for root in "$VRDD_WORK_ROOT/DOCO_SM/runs" "${VRDD_5080_ROOT:?set VRDD_5080_ROOT}/work_closed/DOCO_SM/runs"; do
  [ -d "$root" ] || continue
  echo "== complete domains under $root (DCP and closed arms):" | tee -a "$S"
  find "$root" -path "*/_*" -prune -o -name COMPLETE.json -newermt "2026-11-21 17:00" -print 2>/dev/null \
    | sed "s#$root/##" | sort | tee -a "$S"
  find "$root" -mindepth 4 -maxdepth 4 -type d -path "*/main/*" ! -path "*/_*" 2>/dev/null | while read -r d; do
    if [ ! -f "$d/COMPLETE.json" ]; then
      rel=${d#"$root"/}; dst="$root/_interrupted_$ts/$rel"; mkdir -p "$(dirname "$dst")"; mv "$d" "$dst"
      echo "moved partial $rel -> _interrupted_$ts/" | tee -a "$S"
    fi
  done
done
SRC="$VRDD_5080_ROOT/work_closed/P1CLOSED_SOURCE"
if [ -d "$SRC" ] && [ ! -f "$SRC/SOURCE_MANIFEST.json" ]; then
  mkdir -p "$(dirname "$SRC")/_interrupted_$ts"; mv "$SRC" "$(dirname "$SRC")/_interrupted_$ts/"
  echo "moved partial P1CLOSED_SOURCE -> _interrupted_$ts/" | tee -a "$S"
fi
exec bash research_integration/port_5080/night_chain.sh
