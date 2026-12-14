#!/usr/bin/env bash
# SM13 stage 2 (A13, A13-G3; pre-authorised) then SM14 (A14, SM14-A1): G0 -> screen -> verdict -> confirmation only on GO.
# One GPU job at a time; commit + push after every stream (push failure tolerated, retried at the next commit).
#   nohup bash research_integration/port_5080/sm13_sm14_chain.sh > research_integration/port_5080/PACE_FINAL/sm13_sm14_20261209.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/../.."
source research_integration/port_5080/online/env_p11.sh
P=research_integration/port_5080; S=research_integration/strong_method
STATUS=$P/PACE_FINAL/sm13_sm14_status.tsv
INC_WORK=$VRDD_WORK_ROOT; LAI_WORK=$VRDD_5080_ROOT/work_laion
log() { echo "$(date '+%F %T') $*"; }
mark() { printf '%s\t%s\t%s\t%s\n' "$(date '+%F %T')" "$1" "$2" "$3" >> "$STATUS"; log "STAGE $1 -> $2 ($3)"; }
gpu_idle() { while nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q .; do sleep 60; done; }
commit() {
  local msg=$1; shift
  git add -f -- "$@" 2>/dev/null || true
  if ! git diff --cached --quiet; then
    git commit -q -m "$msg" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" && log "commit $(git log --oneline -1)"
  fi
  git push -q origin setup-5080 2>&1 | tail -1 || log "push failed (retry at next commit)"
}
copy_small() {  # copy_small <work_root> <tag> <stream> <arm> <dest>
  for d in "$1"/DOCO_SM/runs/"$2"/"$3"/"$4"/*/; do
    [ -d "$d" ] || continue
    o=$5/$(basename "$d"); mkdir -p "$o"
    for f in metrics.json COMPLETE.json batches.csv run_state.json; do [ -f "$d/$f" ] && cp "$d/$f" "$o/"; done
  done
}
run_stream() {  # run_stream <bench> <stream> <arm> <seed> <tag> ; one retry if the domain log shows OOM
  local bn=$1 st=$2 arm=$3 sd=$4 tag=$5 runner pre
  if [ "$bn" = imagenet_c ]; then runner=run_stream_linux.sh; pre=""; else runner=run_stream_laion.sh; pre="laion_"; fi
  for attempt in 1 2; do
    gpu_idle
    if bash $P/$runner "$st" "$arm" "$sd" "$tag"; then return 0; fi
    if grep -qil "out of memory" $P/logs/${pre}${tag}_${st}_${arm}_s${sd}_*.log 2>/dev/null && [ $attempt = 1 ]; then
      log "OOM in $bn $st $arm s$sd: moving the incomplete domain to failures and retrying once"
      w=$INC_WORK; [ "$bn" = laion_c ] && w=$LAI_WORK
      for d in "$w"/DOCO_SM/runs/"$tag"/"$st"/"$arm"/*/; do
        [ -f "$d/COMPLETE.json" ] || { mkdir -p "$w/DOCO_SM/failures"; mv "$d" "$w/DOCO_SM/failures/$(basename "$d")_${tag}_${st}_${arm}_$(date +%s)"; }
      done
      continue
    fi
    return 1
  done
  return 1
}
( while true; do log "GPU $(nvidia-smi --query-gpu=temperature.gpu,memory.used,utilization.gpu,power.draw --format=csv,noheader)"; sleep 600; done ) &
MON=$!; trap 'kill $MON 2>/dev/null' EXIT

# ================= SM13 stage 2: PO_LR_MLL2 (run_sm12.py, no retuning) =================
export VRDD_HARNESS=run_sm12
T13=$(date +%s); BLK13=0
SPECS_INC="textures:1:main textures:2:seed2 textures:3:seed3 inaturalist:1:main inaturalist:2:seed2 inaturalist:3:seed3
sun:1:main sun:2:seed2 sun:3:seed3 ssb_hard:1:main ssb_hard:2:seed2 ssb_hard:3:seed3 ninco:1:main ninco:2:seed2 ninco:3:seed3
places365:2:seed2 places365:3:seed3"
for spec in $SPECS_INC; do
  IFS=: read -r st sd tag <<< "$spec"
  if run_stream imagenet_c "$st" PO_LR_MLL2 "$sd" "$tag"; then mark "SM13_inc_${st}_s${sd}" DONE "$tag"; else mark "SM13_inc_${st}_s${sd}" BLOCKED "see logs/${tag}_${st}_PO_LR_MLL2_s${sd}_*.log"; BLK13=1; fi
  copy_small "$INC_WORK" "$tag" "$st" PO_LR_MLL2 $P/sm13/runs/imagenet_c/$tag/$st
  commit "SM13 stage 2 (A13): PO_LR_MLL2 IN-C $st seed $sd" $P/sm13/runs $STATUS $P/logs/pipeline.txt
done
for st in places365 textures inaturalist sun ssb_hard ninco; do
  for spec in 1:L_main 2:seed2_laion 3:seed3_laion; do
    IFS=: read -r sd tag <<< "$spec"
    if run_stream laion_c "$st" PO_LR_MLL2 "$sd" "$tag"; then mark "SM13_laion_${st}_s${sd}" DONE "$tag"; else mark "SM13_laion_${st}_s${sd}" BLOCKED "see logs/laion_${tag}_${st}_PO_LR_MLL2_s${sd}_*.log"; BLK13=1; fi
    copy_small "$LAI_WORK" "$tag" "$st" PO_LR_MLL2 $P/sm13/runs/laion_c/$tag/$st
    commit "SM13 stage 2 (A13): PO_LR_MLL2 LAION-C $st seed $sd" $P/sm13/runs $STATUS $P/logs/pipeline.txt
  done
done
log "SM13 stage 2 GPU hours ~ $(( ($(date +%s) - T13) / 3600 ))"
( set -euo pipefail; OPENBLAS_NUM_THREADS=8 python -B -m research_integration.strong_method.sm13_analyze stage2 ) \
  && mark SM13_stage2_verdict DONE "$(python3 -c "import json;print(json.load(open('$P/PACE_FINAL/16_triade_mll2/verdict.json'))['verdict'])")" \
  || mark SM13_stage2_verdict FAILED "analysis error, see log"
commit "SM13 stage 2 (A13): verdict, STAGE2.md, per-domain CSV" $P/PACE_FINAL/16_triade_mll2 $STATUS
log "SM13 STAGE 2 FINISHED"

# ================= SM14: G0 -> screen -> verdict -> confirmation on GO (SM14-A1) =================
export VRDD_HARNESS=run_sm14
export SM14_K2_SRC=$(realpath $P/source_stats_3060.pt)
D14=$P/PACE_FINAL/17_triade_dacl
gpu_idle
G0OK=0
(
  set -euo pipefail
  export SM14_DROOT=$DB0_OUT/dinov2_l14_lc SM14_V_TAG=main
  python -B -m research_integration.port_5080.run_sm_linux --stream places365 --run PO_LR_DACL0_ALL --seed 1 --tag sm14gate \
    --domain-index 0 --batches 20 > $P/logs/sm14gate_places365_PO_LR_DACL0_ALL_s1_00.log 2>&1
  OPENBLAS_NUM_THREADS=8 python -B -m research_integration.strong_method.sm14_analyze g0
) && { G0OK=1; mark SM14_G0 PASS "gates.json G0"; } || mark SM14_G0 BLOCKED "see gates.json / logs/sm14gate_*"
copy_small "$INC_WORK" sm14gate places365 PO_LR_DACL0_ALL $P/sm14/runs/imagenet_c/sm14gate/places365
commit "SM14 (A14): gate G0 (lambda-0 parity, 20 batches)" $D14 $P/sm14/runs $STATUS $P/logs/sm14gate_places365_PO_LR_DACL0_ALL_s1_00.log
if [ $G0OK = 1 ]; then
  export SM14_DROOT=$DB0_OUT/dinov2_l14_lc; unset SM14_V_TAG
  SCR_OK=1
  for arm in PO_LR_DACL1_ALL PO_LR_DACL10_ALL; do
    if run_stream imagenet_c places365 $arm 1 main; then mark "SM14_screen_${arm}" DONE main; else mark "SM14_screen_${arm}" BLOCKED "see logs"; SCR_OK=0; fi
    copy_small "$INC_WORK" main places365 $arm $P/sm14/runs/imagenet_c/main/places365
    commit "SM14 (A14): screen run $arm places365 seed 1" $P/sm14/runs $STATUS $P/logs/pipeline.txt
  done
  V=BLOCKED
  if [ $SCR_OK = 1 ]; then
    V=$(OPENBLAS_NUM_THREADS=8 python -B -m research_integration.strong_method.sm14_analyze screen | tail -1 | awk '{print $1}')
  fi
  SEL=$(python3 -c "import json;print(json.load(open('$D14/verdict.json')).get('selected',''))" 2>/dev/null || echo "")
  mark SM14_screen_verdict "$V" "selected $SEL"
  commit "SM14 (A14): screen verdict $V (selected $SEL), SCREEN.md, gates E0" $D14 $STATUS
  if [ "$V" = GO ]; then
    log "SM14 screen GO -> confirmation with $SEL (SM14-A1)"
    for spec in $SPECS_INC; do
      IFS=: read -r st sd tag <<< "$spec"
      if run_stream imagenet_c "$st" "$SEL" "$sd" "$tag"; then mark "SM14_conf_inc_${st}_s${sd}" DONE "$tag"; else mark "SM14_conf_inc_${st}_s${sd}" BLOCKED "see logs"; fi
      copy_small "$INC_WORK" "$tag" "$st" "$SEL" $P/sm14/runs/imagenet_c/$tag/$st
      commit "SM14 confirmation (SM14-A1): $SEL IN-C $st seed $sd" $P/sm14/runs $STATUS $P/logs/pipeline.txt
    done
    export SM14_DROOT=$DB0_OUT/dinov2_l14_lc/laion_c
    for st in places365 textures inaturalist sun ssb_hard ninco; do
      for spec in 1:L_main 2:seed2_laion 3:seed3_laion; do
        IFS=: read -r sd tag <<< "$spec"
        if run_stream laion_c "$st" "$SEL" "$sd" "$tag"; then mark "SM14_conf_laion_${st}_s${sd}" DONE "$tag"; else mark "SM14_conf_laion_${st}_s${sd}" BLOCKED "see logs"; fi
        copy_small "$LAI_WORK" "$tag" "$st" "$SEL" $P/sm14/runs/laion_c/$tag/$st
        commit "SM14 confirmation (SM14-A1): $SEL LAION-C $st seed $sd" $P/sm14/runs $STATUS $P/logs/pipeline.txt
      done
    done
    ( set -euo pipefail; OPENBLAS_NUM_THREADS=8 python -B -m research_integration.strong_method.sm14_analyze confirm "$SEL" ) \
      && mark SM14_confirm_verdict DONE "$(python3 -c "import json;print(json.load(open('$D14/confirm_verdict.json'))['verdict'])")" \
      || mark SM14_confirm_verdict FAILED "analysis error"
    commit "SM14 confirmation (SM14-A1): verdict" $D14 $STATUS
  else
    log "SM14 screen $V: stop (no confirmation)"
  fi
fi
log "SM13/SM14 CHAIN DONE"
