#!/usr/bin/env bash
# PART 20 CPU queue (§5.3): X15, X1, X2, X3, X4, X7, X8, X13, X14, X16. nice 19, 2 BLAS threads per worker.
set -uo pipefail
cd "$(dirname "$0")/../../.."
source research_integration/port_5080/online/env_p11.sh
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
L=research_integration/port_5080/PACE_FINAL/20_part20/logs; mkdir -p $L
for x in ${XS:-x15 x1 x2 x3 x4 x7 x8 x13 x14 x16}; do
  echo "$(date '+%F %T') START $x" >> $L/cpu_chain.txt
  nice -n 19 python -B -m research_integration.port_5080.pace_final.part20_$x > $L/$x.log 2>&1
  echo "$(date '+%F %T') END $x rc=$?" >> $L/cpu_chain.txt
done
echo "$(date '+%F %T') CPU CHAIN DONE" >> $L/cpu_chain.txt
