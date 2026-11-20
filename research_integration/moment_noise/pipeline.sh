#!/bin/bash
cd "/c/Users/s2/cl try/DOCO"
PY=reproduction_setup/.runtime/mamba/envs/doco/python.exe; M="-B -m research_integration.moment_noise.run_mn"
D=research_integration/moment_noise/logs; L=$D/pipeline.txt
st(){ n=$1; shift; echo "$(date +%H:%M:%S) START $n" >> $L; "$@" > $D/$n.log 2>&1; rc=$?; echo "$(date +%H:%M:%S) EXIT $n $rc" >> $L; return $rc; }
die(){ echo "$(date +%H:%M:%S) FAILED $1" >> $L; echo DONE >> $L; exit 1; }
for arm in A0 ADD_RAND; do for i in $(seq 0 14); do
  st m_${arm}_$(printf %02d $i) $PY $M --run $arm --domain-index $i --tag main || die "$arm $i"
done; done
st attribution env CUDA_VISIBLE_DEVICES=-1 $PY -B -m research_integration.moment_noise.attribution_mn || die attribution
echo DONE >> $L
