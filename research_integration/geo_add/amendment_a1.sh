#!/bin/bash
cd "/c/Users/s2/cl try/DOCO"
PY=reproduction_setup/.runtime/mamba/envs/doco/python.exe
L=research_integration/geo_add/logs/pipeline.txt; D=research_integration/geo_add/logs
until grep -q "^DONE" $L; do sleep 60; done
grep -q "STAGE1_GATE True" $L || { echo "$(date +%H:%M:%S) A1_SKIPPED (no Stage 2)" >> $L; exit 0; }
grep -q "FAILED" $L && { echo "$(date +%H:%M:%S) A1_SKIPPED (pipeline failure)" >> $L; exit 0; }
sed -i '$ d' $L   # remove the pipeline DONE so the monitor keeps following A1
for s in textures inaturalist sun ssb_hard ninco; do for i in $(seq 0 14); do
  n=s2_${s}_RAND_$(printf %02d $i); echo "$(date +%H:%M:%S) START a1 $s $i" >> $L
  $PY -B -m research_integration.geo_add.run_add --run ADD_RAND --stream $s --domain-index $i --tag main > $D/$n.log 2>&1; rc=$?
  echo "$(date +%H:%M:%S) EXIT $n $rc" >> $L; [ $rc -ne 0 ] && { echo "$(date +%H:%M:%S) A1_FAILED $s $i" >> $L; echo DONE >> $L; exit 1; }
done; done
echo "$(date +%H:%M:%S) A1_COMPLETE" >> $L; echo DONE >> $L
