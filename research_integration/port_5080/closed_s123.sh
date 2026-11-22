#!/usr/bin/env bash
# Closed-set ImageNet-C seeds 1-3 (PROTOCOL_CLOSED.md + Amendment C1). Seed 1: A0 parity gate (domain 0, bitwise vs closed
# cache) -> Source -> A0_ALL, PO_LR, PO_LR_ALL. Seeds 2-3: A0, A0_ALL, PO_LR, PO_LR_ALL (tags seed2 / seed3, harness replicate).
# Resume-safe (complete domains skipped). Writes only under VRDD_5080_ROOT/work_closed (overlay on a writable disk).
set -uo pipefail
: "${VRDD_WORK_ROOT:?source env_5080.sh first}"; : "${VRDD_5080_ROOT:?set VRDD_5080_ROOT}"
export VRDD_P1_ROOT="$VRDD_WORK_ROOT/P1CLOSED/P1"; export VRDD_WORK_ROOT="$VRDD_5080_ROOT/work_closed"
case "$VRDD_WORK_ROOT" in /mnt/data_recovery*) echo "work root on the read-only SSD: refuse"; exit 1;; esac
mkdir -p "$VRDD_WORK_ROOT" && touch "$VRDD_WORK_ROOT/.rw" && rm "$VRDD_WORK_ROOT/.rw" || { echo "work root not writable"; exit 1; }
L=research_integration/port_5080/logs; mkdir -p "$L"; S=$L/closed_s123_summary.txt
say() { echo "$(date '+%F %T') $*" | tee -a "$S"; }
r() { bash research_integration/port_5080/run_stream_closed.sh places365 "$@"; }
say "closed s1-3 start"
r A0 1 main 0 0 || { say "A0 seed-1 parity gate FAILED: stop"; exit 1; }
say "A0 seed-1 domain 0 done (parity checked by the harness)"
if [ ! -f "$VRDD_WORK_ROOT/P1CLOSED_SOURCE/SOURCE_MANIFEST.json" ]; then
  python -B -m research_integration.port_5080.closed_source --output-root "$VRDD_WORK_ROOT/P1CLOSED_SOURCE" || { say "Source FAILED: stop"; exit 1; }; fi
say "Source COMPLETE"
for arm in A0_ALL PO_LR PO_LR_ALL; do r $arm 1 main && say "seed1 $arm COMPLETE" || { say "seed1 $arm FAILED: stop"; exit 1; }; done
for sd in 2 3; do for arm in A0 A0_ALL PO_LR PO_LR_ALL; do
  r $arm $sd seed$sd && say "seed$sd $arm COMPLETE" || { say "seed$sd $arm FAILED: stop"; exit 1; }; done; done
say "closed s1-3 end"
