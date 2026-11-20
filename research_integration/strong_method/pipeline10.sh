#!/bin/bash
# SM-5A1 reorder (PROTOCOL_SM5.md), then the remaining SM-4 queue (pipeline5 logic; COMPLETE domains skipped).
cd "/c/Users/s2/cl try/DOCO"
export PYTHONIOENCODING=utf-8
PY=reproduction_setup/.runtime/mamba/envs/doco/python.exe
L=research_integration/strong_method/logs/pipeline.txt
busy(){ powershell -NoProfile -ExecutionPolicy Bypass -File research_integration/strong_method/busy.ps1 | tr -d "[:space:]"; }
while [ "$(busy)" != "0" ]; do sleep 20; done
echo "$(date +%H:%M:%S) PIPELINE10 start (POLRSE inserted after POLRS3)" >> $L
run(){ mod=$1; stream=$2; arm=$3; sd=$4; tag=$5; name=$6; nbat=$7
 for i in $(seq 0 14); do
  f=/e/DOCO_SM/runs/$tag/$stream/$arm/$(printf %02d $i)_*/COMPLETE.json
  if [ -z "$nbat" ] && ls $f >/dev/null 2>&1; then continue; fi
  echo "$(date +%H:%M:%S) START $name $i" >> $L
  lg=research_integration/strong_method/logs/${name}_${stream}_$(printf %02d $i).log
  $PY -B -m research_integration.strong_method.$mod --stream $stream --run $arm --seed $sd --tag $tag --domain-index $i ${nbat:+--batches $nbat} > $lg 2>&1
  rc=$?; echo "$(date +%H:%M:%S) EXIT $name $i $rc $stream $(grep -E '^ARM .* OK' $lg)" >> $L
  [ $rc -ne 0 ] && { echo "FAILED $name $stream $i" >> $L; echo DONE10 >> $L; exit 1; }
  [ -n "$nbat" ] && return 0
 done; }
run run_sm5 places365 PO_LR 1 main PO_LR
run run_sm5 places365 PO_LR_ALL 1 main POLR_ALL
run run_sm5 places365 PO_LR 2 seed2 POLRS2
if [ ! -f /e/DOCO_SM/se/feats_val.npz ]; then
  echo "$(date +%H:%M:%S) START SE_EXTRACT" >> $L
  $PY -B -m research_integration.strong_method.se_extract > research_integration/strong_method/logs/se_extract.log 2>&1
  rc=$?; echo "$(date +%H:%M:%S) EXIT SE_EXTRACT 0 $rc $(grep -E '^(train|val)' research_integration/strong_method/logs/se_extract.log | tr -s '[:space:]' ' ')" >> $L
  [ $rc -ne 0 ] && echo "SE_EXTRACT_FAILED (non-blocking)" >> $L
fi
run run_sm5 places365 PO_LR 3 seed3 POLRS3
run run_sm7 places365 POLRSE 1 main POLRSE
run run_sm6 places365 POMW_ALL 1 main POMW_ALL
run run_sm6 places365 MW_ALL 1 main MW_ALL
run run_sm4 places365 A0_ALL 2 seed2 ALLS2
run run_sm4 places365 A0_ALL 3 seed3 ALLS3
for sd in 4 5 6; do run run_sm4 places365 A0 $sd seed$sd A0S$sd; done
for st in textures inaturalist sun ssb_hard ninco; do
  run run_sm4 $st A0_ALL 1 main ALLS1
  run run_sm4 $st A0 2 seed2 A0S2
  run run_sm4 $st A0 3 seed3 A0S3
done
for sd in 7 8 9; do run run_sm4 places365 A0 $sd seed$sd A0S$sd; done
echo DONE10 >> $L
