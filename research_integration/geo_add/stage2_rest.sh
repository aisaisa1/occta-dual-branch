#!/bin/bash
# GEO-ADD Stage 2 (frozen, gate passed), resumed by user decision 2026-11-16: ADD on inaturalist, ssb_hard (remaining frozen Stage 2 streams) (order changed; streams independent)
cd "/c/Users/s2/cl try/DOCO"
PY=reproduction_setup/.runtime/mamba/envs/doco/python.exe; M="-B -m research_integration.geo_add.run_add"
D=research_integration/geo_add/logs; L=$D/stage2.txt
for s in inaturalist ssb_hard; do for i in $(seq 0 14); do
  n=s2_${s}_$(printf %02d $i); echo "$(date +%H:%M:%S) START $n" >> $L
  $PY $M --run ADD --stream $s --domain-index $i --tag main > $D/$n.log 2>&1; rc=$?
  echo "$(date +%H:%M:%S) EXIT $n $rc" >> $L; [ $rc -ne 0 ] && { echo "$(date +%H:%M:%S) FAILED $s $i" >> $L; echo DONE >> $L; exit 1; }
done; echo "$(date +%H:%M:%S) STREAM_DONE $s" >> $L; done
echo DONE >> $L
