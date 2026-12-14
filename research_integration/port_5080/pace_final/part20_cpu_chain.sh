#!/usr/bin/env bash
# PART 20 CPU queue (§5.3): X15, X1, X2, X3, X4, X7, X8, X13, X14, X16. nice 19, see export line for threads.
# Resume-safe: part20_ck stores each finished stream-seed unit; a stage with a .done marker is skipped.
set -uo pipefail
cd "$(dirname "$0")/../../.."
source research_integration/port_5080/online/env_p11.sh
# 4 workers x 1 BLAS thread since 2026-12-13 18:00: two unclean host reboots (15:13, 17:36) under full CPU + GPU load
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PART20_JOBS=${PART20_JOBS:-4}
L=research_integration/port_5080/PACE_FINAL/20_part20/logs; mkdir -p $L
for x in ${XS:-x15 x1 x2 x3 x4 x7 x8 x13 x14 x16}; do
  [ -f $L/$x.done ] && continue
  echo "$(date '+%F %T') START $x" >> $L/cpu_chain.txt
  nice -n 19 python -B -m research_integration.port_5080.pace_final.part20_ck $x > $L/$x.log 2>&1
  rc=$?; [ $rc -eq 0 ] && touch $L/$x.done
  echo "$(date '+%F %T') END $x rc=$rc" >> $L/cpu_chain.txt
done
echo "$(date '+%F %T') CPU CHAIN DONE" >> $L/cpu_chain.txt
