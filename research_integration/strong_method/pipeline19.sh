cd "/c/Users/s2/cl try/DOCO"
export PYTHONIOENCODING=utf-8
PY=reproduction_setup/.runtime/mamba/envs/doco/python.exe
L=research_integration/strong_method/logs/pipeline.txt
export HF_HUB_OFFLINE=1   # pipeline17 LAION_P1 failed on an Avast SSL check to huggingface.co; weights are cached locally
busy(){ powershell -NoProfile -ExecutionPolicy Bypass -File research_integration/strong_method/busy.ps1 | tr -d "[:space:]"; }
while [ "$(busy)" != "0" ]; do sleep 20; done
echo "$(date +%H:%M:%S) PIPELINE19 start (LAION-C seeds 2-3; tags seed<k>_laion, run_sm8 requires a seed<k> tag)" >> $L
fail(){ echo "FAILED $1" >> $L; echo DONE19 >> $L; exit 1; }
run(){ mod=$1; stream=$2; arm=$3; sd=$4; tag=$5; name=$6; nd=$7; pref=$8
 for i in $(seq 0 $((nd-1))); do
  f=/e/DOCO_SM/runs/$tag/$stream/$arm/$(printf %02d $i)_*/COMPLETE.json
  if ls $f >/dev/null 2>&1; then continue; fi
  echo "$(date +%H:%M:%S) START $name $i" >> $L
  lg=research_integration/strong_method/logs/${name}_${stream}_$(printf %02d $i).log
  $PY -B -m $pref.$mod --stream $stream --run $arm --seed $sd --tag $tag --domain-index $i > $lg 2>&1
  rc=$?; echo "$(date +%H:%M:%S) EXIT $name $i $rc $stream $(grep -E '^ARM .* OK' $lg)" >> $L
  [ $rc -ne 0 ] && fail "$name $stream $i"
 done; }
S=research_integration.strong_method; LC=research_integration.laion_c
LS="places365 textures inaturalist sun ssb_hard ninco"
for st in $LS; do run run_sm_laion $st A0 2 seed2_laion LA0S2 6 $LC; run run_sm_laion $st A0 3 seed3_laion LA0S3 6 $LC; done
for st in $LS; do run run_sm_laion $st PO_LR 2 seed2_laion LPOLRS2 6 $LC; run run_sm_laion $st PO_LR 3 seed3_laion LPOLRS3 6 $LC; done
for st in $LS; do run run_sm_laion $st PO_LR_ALL 2 seed2_laion LPOLRALLS2 6 $LC; run run_sm_laion $st PO_LR_ALL 3 seed3_laion LPOLRALLS3 6 $LC; done
echo DONE19 >> $L
