#!/bin/bash
# SM-3 queue after SM-2 (DONE2): source stats n=10/class -> SS10 (dose-response) -> DOCO+P1 seed replicates 2, 3.
cd "/c/Users/s2/cl try/DOCO"
export PYTHONIOENCODING=utf-8
PY=reproduction_setup/.runtime/mamba/envs/doco/python.exe
L=research_integration/strong_method/logs/pipeline.txt
until grep -q "^DONE2" $L; do sleep 30; done
grep -q "^FAILED" $L && { echo "SM3 not started: earlier failure" >> $L; exit 1; }
echo "$(date +%H:%M:%S) START SRCSTATS n10" >> $L
SM_N_PER_CLASS=10 $PY -B -m research_integration.strong_method.src_stats > research_integration/strong_method/logs/src_stats_n10.log 2>&1 || { echo "FAILED srcstats" >> $L; echo DONE3 >> $L; exit 1; }
echo "$(date +%H:%M:%S) EXIT SRCSTATS 0 0 $(tr -d '\n' < /e/DOCO_SM/src_stats_n10.json | head -c 200)" >> $L
run(){ arm=$1; sd=$2; tag=$3; name=$4
 for i in $(seq 0 14); do
  echo "$(date +%H:%M:%S) START $name $i" >> $L
  $PY -B -m research_integration.strong_method.run_sm3 --run $arm --seed $sd --tag $tag --domain-index $i > research_integration/strong_method/logs/${name}_$(printf %02d $i).log 2>&1
  rc=$?; echo "$(date +%H:%M:%S) EXIT $name $i $rc $(grep -E '^ARM .* OK' research_integration/strong_method/logs/${name}_$(printf %02d $i).log)" >> $L
  [ $rc -ne 0 ] && { echo "FAILED $name $i" >> $L; echo DONE3 >> $L; exit 1; }
 done; }
run SS10 1 main SS10
run A0 2 seed2 A0S2
run A0 3 seed3 A0S3
echo DONE3 >> $L
