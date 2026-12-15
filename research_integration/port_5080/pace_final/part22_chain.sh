#!/bin/bash
# PART 22 chain: one process, stages in order, load gate (nproc --all), commit + push per stage to part22-method.
#   STAGES="g1 n1 m1dev" bash part22_chain.sh
set -u
W=/home/aisya/work/port5080_part22; O=$W/research_integration/port_5080/PACE_FINAL/22_method; L=$O/logs; mkdir -p $L
exec 9>$L/chain.lock; flock -n 9 || { echo "chain already running"; exit 1; }
cd $W
source /home/aisya/work/occta-dual-branch/research_integration/port_5080/online/env_p11.sh >/dev/null 2>&1
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 PYTHONPATH=$W
NP=$(nproc --all)
for s in ${STAGES}; do
  while awk -v n=$NP '{exit !($1 > n-2)}' /proc/loadavg; do echo "$(date '+%F %T') load high, wait" >> $L/chain.txt; sleep 60; done
  echo "$(date '+%F %T') START $s load $(cut -d' ' -f1-3 /proc/loadavg)" >> $L/chain.txt
  nice -n 19 python -B -m research_integration.port_5080.pace_final.part22_method $s >> $L/$s.log 2>&1; rc=$?
  echo "$(date '+%F %T') END $s rc=$rc load $(cut -d' ' -f1-3 /proc/loadavg)" >> $L/chain.txt
  [ $rc -ne 0 ] && { echo "$(date '+%F %T') STOP after $s" >> $L/chain.txt; exit $rc; }
  git add -A $O research_integration/port_5080/pace_final/part22_method.py research_integration/port_5080/pace_final/part22_chain.sh
  git commit -q -m "PART 22 stage $s: COMPLETE

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" && for i in 1 2 3 4; do git push -q origin part22-method && break; sleep $((i*10)); done
done
echo "$(date '+%F %T') CHAIN DONE ${STAGES}" >> $L/chain.txt
