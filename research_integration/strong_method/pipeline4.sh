#!/bin/bash
# SM-4 Places: classification seeds 4..9 and detection A0_ALL seeds 2,3 (PROTOCOL_SM4.md), after DONE3.
cd "/c/Users/s2/cl try/DOCO"
export PYTHONIOENCODING=utf-8
PY=reproduction_setup/.runtime/mamba/envs/doco/python.exe
L=research_integration/strong_method/logs/pipeline.txt
until grep -q "^DONE3" $L; do sleep 30; done
grep -q "^FAILED" $L && { echo "SM4 not started: earlier failure" >> $L; exit 1; }
run(){ arm=$1; sd=$2; tag=$3; name=$4
 for i in $(seq 0 14); do
  echo "$(date +%H:%M:%S) START $name $i" >> $L
  $PY -B -m research_integration.strong_method.run_sm3 --run $arm --seed $sd --tag $tag --domain-index $i > research_integration/strong_method/logs/${name}_$(printf %02d $i).log 2>&1
  rc=$?; echo "$(date +%H:%M:%S) EXIT $name $i $rc $(grep -E '^ARM .* OK' research_integration/strong_method/logs/${name}_$(printf %02d $i).log)" >> $L
  [ $rc -ne 0 ] && { echo "FAILED $name $i" >> $L; echo DONE4 >> $L; exit 1; }
 done; }
run A0_ALL 2 seed2 ALLS2
run A0_ALL 3 seed3 ALLS3
for sd in 4 5 6 7 8 9; do run A0 $sd seed$sd A0S$sd; done
echo DONE4 >> $L
