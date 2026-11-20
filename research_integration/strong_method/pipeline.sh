#!/bin/bash
# SM-1: PO, ML, PO_ML full Places continual (PROTOCOL.md). Stops on first failure.
cd "/c/Users/s2/cl try/DOCO"
export PYTHONIOENCODING=utf-8
PY=reproduction_setup/.runtime/mamba/envs/doco/python.exe
L=research_integration/strong_method/logs/pipeline.txt
for arm in ${ARMS:-PO ML PO_ML}; do for i in $(seq 0 14); do
  echo "$(date +%H:%M:%S) START $arm $i" >> $L
  $PY -B -m research_integration.strong_method.run_sm --run $arm --domain-index $i --tag main > research_integration/strong_method/logs/${arm}_$(printf %02d $i).log 2>&1
  rc=$?; echo "$(date +%H:%M:%S) EXIT $arm $i $rc $(grep -E '^(PO|ML|PO_ML|A0) .* OK' research_integration/strong_method/logs/${arm}_$(printf %02d $i).log)" >> $L
  [ $rc -ne 0 ] && { echo "FAILED $arm $i" >> $L; echo DONE >> $L; exit 1; }
done; done
echo DONE >> $L
