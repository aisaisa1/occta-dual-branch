#!/usr/bin/env bash
# PART 18 section 2 smokes (A18): per new method, wrapper gate on IN-C places365 domain 0 (native octta_main.py vs wrapped,
# baselines18/gate18.py) = IN-C smoke, then a LAION places365 domain-0 wrapped smoke. One GPU job at a time.
set -uo pipefail
cd "$(dirname "$0")/../../.."
source research_integration/port_5080/online/env_p11.sh
export K2P_ROOT=$VRDD_5080_ROOT/BASELINES_18
L=research_integration/port_5080/k2_plugin/launch.py
LOG=research_integration/port_5080/BASELINES_18/smoke18.log
for m in ${METHODS:-source tent eata eatacome sar sarcome dpcore stamp cotta}; do
  for spec in "native gate_native imagenet_c gaussian_noise" "wrapped gate_wrapped imagenet_c gaussian_noise" "wrapped smoke_laion laion_c mosaic"; do
    set -- $spec
    shared=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)
    t0=$(date +%s)
    python -B $L --bench $3 --methods $m --datasets places365 --root $2 --types $4 --entry $1 > $K2P_ROOT/smoke_last.out 2>&1; rc=$?
    echo -e "$(date '+%F %T')\t$m\t$2\t$3\trc=$rc\twall_s=$(( $(date +%s) - t0 ))\tother_procs_at_start=$shared\t$(tail -1 $K2P_ROOT/smoke_last.out)" >> $LOG
  done
  python -B research_integration/port_5080/baselines18/gate18.py imagenet_c $m places365 >> $LOG 2>&1 || echo "GATE FAIL $m" >> $LOG
done
echo "SMOKE18 DONE $(date '+%F %T')" >> $LOG
