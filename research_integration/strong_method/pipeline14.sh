#!/bin/bash
# Amendment SM5-A2 (2026-11-17): validate the current best configuration, VRDD-PO (PO_LR classification + PO_LR_ALL detection).
# Places: PO_LR_ALL seeds 2,3 (multi-seed detection path). Held-out streams: PO_LR s1 + PO_LR_ALL s1 per stream, then PO_LR s2/s3.
cd "/c/Users/s2/cl try/DOCO"
export PYTHONIOENCODING=utf-8
PY=reproduction_setup/.runtime/mamba/envs/doco/python.exe
L=research_integration/strong_method/logs/pipeline.txt
busy(){ powershell -NoProfile -ExecutionPolicy Bypass -File research_integration/strong_method/busy.ps1 | tr -d "[:space:]"; }
while [ "$(busy)" != "0" ]; do sleep 20; done
echo "$(date +%H:%M:%S) PIPELINE14 start (SM5-A3: held-out seeds 2-3 for DOCO and detection path; DOCO seed 4 for C1)" >> $L
run(){ mod=$1; stream=$2; arm=$3; sd=$4; tag=$5; name=$6
 for i in $(seq 0 14); do
  f=/e/DOCO_SM/runs/$tag/$stream/$arm/$(printf %02d $i)_*/COMPLETE.json
  if ls $f >/dev/null 2>&1; then continue; fi
  echo "$(date +%H:%M:%S) START $name $i" >> $L
  lg=research_integration/strong_method/logs/${name}_${stream}_$(printf %02d $i).log
  $PY -B -m research_integration.strong_method.$mod --stream $stream --run $arm --seed $sd --tag $tag --domain-index $i > $lg 2>&1
  rc=$?; echo "$(date +%H:%M:%S) EXIT $name $i $rc $stream $(grep -E '^ARM .* OK' $lg)" >> $L
  [ $rc -ne 0 ] && { echo "FAILED $name $stream $i" >> $L; echo DONE14 >> $L; exit 1; }
 done; }
for st in textures inaturalist sun ssb_hard ninco; do
  run run_sm5 $st A0 2 seed2 A0S2
  run run_sm5 $st A0 3 seed3 A0S3
done
for st in textures inaturalist sun ssb_hard ninco; do
  run run_sm5 $st PO_LR_ALL 2 seed2 POLRALLS2
  run run_sm5 $st PO_LR_ALL 3 seed3 POLRALLS3
done
run run_sm5 places365 A0 4 seed4 A0S4
for st in textures inaturalist sun ssb_hard ninco; do
  run run_sm5 $st A0 4 seed4 A0S4
done
echo DONE14 >> $L
