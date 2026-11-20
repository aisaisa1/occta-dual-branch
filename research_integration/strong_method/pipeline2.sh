#!/bin/bash
# SM-2 queue (PROTOCOL_SM2.md): waits for SM-1 pipeline DONE, then SS and A0_ALL full Places via run_sm2.py.
cd "/c/Users/s2/cl try/DOCO"
export PYTHONIOENCODING=utf-8
PY=reproduction_setup/.runtime/mamba/envs/doco/python.exe
L=research_integration/strong_method/logs/pipeline.txt
until grep -q "^DONE" $L; do sleep 30; done
grep -q "^FAILED" $L && { echo "SM2 not started: SM1 failed" >> $L; exit 1; }
for arm in ${ARMS2:-SS A0_ALL}; do for i in $(seq 0 14); do
  echo "$(date +%H:%M:%S) START $arm $i" >> $L
  $PY -B -m research_integration.strong_method.run_sm2 --run $arm --domain-index $i --tag main > research_integration/strong_method/logs/${arm}_$(printf %02d $i).log 2>&1
  rc=$?; echo "$(date +%H:%M:%S) EXIT $arm $i $rc $(grep -E '^ARM .* OK' research_integration/strong_method/logs/${arm}_$(printf %02d $i).log)" >> $L
  [ $rc -ne 0 ] && { echo "FAILED $arm $i" >> $L; echo DONE2 >> $L; exit 1; }
done; done
echo DONE2 >> $L
