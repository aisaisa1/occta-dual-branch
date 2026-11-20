cd "/c/Users/s2/cl try/DOCO"
export PYTHONIOENCODING=utf-8
PY=reproduction_setup/.runtime/mamba/envs/doco/python.exe
L=research_integration/strong_method/logs/pipeline.txt
busy(){ powershell -NoProfile -ExecutionPolicy Bypass -File research_integration/strong_method/busy.ps1 | tr -d "[:space:]"; }
until grep -q "^DONE14" $L; do sleep 60; done
while [ "$(busy)" != "0" ]; do sleep 20; done
echo "$(date +%H:%M:%S) PIPELINE15 start (SM9 dropout screen + SM8 C3 + LAION-C)" >> $L
fail(){ echo "FAILED $1" >> $L; echo DONE15 >> $L; exit 1; }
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
# ---- SM9: stochastic-depth screen on Places seed 1 (PROTOCOL_SM9.md)
run run_sm8 places365 PO_LR_DP10 1 main PODP10 15 $S
run run_sm8 places365 PO_LR_DP20 1 main PODP20 15 $S
# ---- C3: calibration smoke (20 batches, not evaluated) then 3 seeds on Places
if [ ! -f research_integration/strong_method/logs/sm8_calibration.json ]; then
  echo "$(date +%H:%M:%S) START SM8CAL" >> $L
  SM8_PS_LR=0.01 $PY -B -m $S.run_sm8 --stream places365 --run PS_LR --seed 1 --tag sm8cal --domain-index 0 --batches 20 > research_integration/strong_method/logs/SM8CAL.log 2>&1 || fail SM8CAL
  $PY -B research_integration/strong_method/calibrate_sm8.py >> $L 2>&1 || fail CALIBRATE
fi
run run_sm8 places365 PS_LR 1 main PSLR 15 $S
run run_sm8 places365 PS_LR 2 seed2 PSLRS2 15 $S
run run_sm8 places365 PS_LR 3 seed3 PSLRS3 15 $S
# ---- LAION-C: P1 reference (DOCO+P1 seed 1, 6 streams x 6 domains)
echo "$(date +%H:%M:%S) START LAION_P1" >> $L
$PY -B -m $LC.run_p1 --arm P1 --resume > research_integration/strong_method/logs/LAION_P1.log 2>&1 || fail LAION_P1
echo "$(date +%H:%M:%S) EXIT LAION_P1 0" >> $L
# ---- LAION-C harness smoke: seed-1 A0 must reproduce the P1 cache bitwise (parity gate), 3 batches
echo "$(date +%H:%M:%S) START LSMOKE" >> $L
$PY -B -m $LC.run_sm_laion --stream places365 --run A0 --seed 1 --tag L_smoke --domain-index 0 --batches 3 > research_integration/strong_method/logs/LSMOKE.log 2>&1 || fail LSMOKE
echo "$(date +%H:%M:%S) EXIT LSMOKE 0" >> $L
LS="places365 textures inaturalist sun ssb_hard ninco"
for st in $LS; do run run_sm_laion $st PO_LR 1 L_main LPOLR 6 $LC; run run_sm_laion $st PO_LR_ALL 1 L_main LPOLRALL 6 $LC; done
for st in $LS; do run run_sm_laion $st A0 2 L_seed2 LA0S2 6 $LC; run run_sm_laion $st A0 3 L_seed3 LA0S3 6 $LC; done
for st in $LS; do run run_sm_laion $st PO_LR 2 L_seed2 LPOLRS2 6 $LC; run run_sm_laion $st PO_LR 3 L_seed3 LPOLRS3 6 $LC; done
for st in $LS; do run run_sm_laion $st PO_LR_ALL 2 L_seed2 LPOLRALLS2 6 $LC; run run_sm_laion $st PO_LR_ALL 3 L_seed3 LPOLRALLS3 6 $LC; done
echo DONE15 >> $L
