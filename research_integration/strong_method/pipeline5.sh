#!/bin/bash
# Resume after 2026-11-17 06:51 planned shutdown (amendment SM4-A1). Resumes A0_ALL seed2 at domain 5 from the verified
# domain-4 boundary; then ALLS3; A0 seeds 4-6 (Places method seed 2); VRDD method seed 1 on 5 held-out streams; A0 seeds 7-9.
cd "/c/Users/s2/cl try/DOCO"
export PYTHONIOENCODING=utf-8
PY=reproduction_setup/.runtime/mamba/envs/doco/python.exe
L=research_integration/strong_method/logs/pipeline.txt
echo "$(date +%H:%M:%S) RESUME after shutdown (SM4-A1)" >> $L
run(){ stream=$1; arm=$2; sd=$3; tag=$4; name=$5; start=${6:-0}
 for i in $(seq $start 14); do
  f=/e/DOCO_SM/runs/$tag/$stream/$arm/$(printf %02d $i)_*/COMPLETE.json
  if ls $f >/dev/null 2>&1; then continue; fi
  echo "$(date +%H:%M:%S) START $name $i" >> $L
  lg=research_integration/strong_method/logs/${name}_${stream}_$(printf %02d $i).log
  $PY -B -m research_integration.strong_method.run_sm4 --stream $stream --run $arm --seed $sd --tag $tag --domain-index $i > $lg 2>&1
  rc=$?; echo "$(date +%H:%M:%S) EXIT $name $i $rc $stream $(grep -E '^ARM .* OK' $lg)" >> $L
  [ $rc -ne 0 ] && { echo "FAILED $name $stream $i" >> $L; echo DONE5 >> $L; exit 1; }
 done; }
run places365 A0_ALL 2 seed2 ALLS2 5
run places365 A0_ALL 3 seed3 ALLS3
for sd in 4 5 6; do run places365 A0 $sd seed$sd A0S$sd; done
for st in textures inaturalist sun ssb_hard ninco; do
  run $st A0_ALL 1 main ALLS1
  run $st A0 2 seed2 A0S2
  run $st A0 3 seed3 A0S3
done
for sd in 7 8 9; do run places365 A0 $sd seed$sd A0S$sd; done
echo DONE5 >> $L
