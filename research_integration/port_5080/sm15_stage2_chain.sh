#!/usr/bin/env bash
# SM15 stage 2 (PROTOCOL_SM15_TRIADE_FCS, amendment A15-L1): LAION-C intensity 1 on the 5080.
# 3b smoke + COST_ESTIMATE (stop if > 30 GPU h) -> 3c P1 caches, DINOv2, harness arms x 3 seeds -> 3d analysis.
# One GPU job at a time (gpu_idle as in sm13_sm14_chain.sh); commit + push after every stream (push failure tolerated).
#   nohup bash research_integration/port_5080/sm15_stage2_chain.sh > $VRDD_5080_ROOT/sm15_stage2.nohup 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/../.."
source research_integration/port_5080/online/env_p11.sh
P=research_integration/port_5080; D=$P/PACE_FINAL/19_triade_fcs
I1P1=$VRDD_5080_ROOT/LAION1_P1; I1W=$VRDD_5080_ROOT/work_laion1
STATUS=$D/stage2_status.tsv; CLOG=$D/stage2_chain.log
STREAMS="places365 textures inaturalist sun ssb_hard ninco"
log() { echo "$(date '+%F %T') $*" | tee -a "$CLOG"; }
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
copy_small() {  # copy_small <tag> <stream> <arm>
  for d in "$I1W"/DOCO_SM/runs/"$1"/"$2"/"$3"/*/; do
    [ -d "$d" ] || continue
    o=$P/sm15/runs/laion_c_i1/$1/$2/$3/$(basename "$d"); mkdir -p "$o"
    for f in metrics.json COMPLETE.json batches.csv run_state.json; do [ -f "$d/$f" ] && cp "$d/$f" "$o/"; done
  done
}
harness_for() { [ "$1" = PO_LR_MLL2 ] && echo run_sm12 || echo run_sm8; }
run_stream() {  # run_stream <stream> <arm> <seed> <tag> ; one retry if the domain log shows OOM (as sm13_sm14_chain.sh)
  local st=$1 arm=$2 sd=$3 tag=$4
  for attempt in 1 2; do
    gpu_idle
    if VRDD_HARNESS=$(harness_for "$arm") bash $P/run_stream_laion1.sh "$st" "$arm" "$sd" "$tag"; then return 0; fi
    if grep -qil "out of memory" $P/logs/laion1_${tag}_${st}_${arm}_s${sd}_*.log 2>/dev/null && [ $attempt = 1 ]; then
      log "OOM in $st $arm s$sd: moving the incomplete domain to failures and retrying once"
      for d in "$I1W"/DOCO_SM/runs/"$tag"/"$st"/"$arm"/*/; do
        [ -f "$d/COMPLETE.json" ] || { mkdir -p "$I1W/DOCO_SM/failures"; mv "$d" "$I1W/DOCO_SM/failures/$(basename "$d")_${tag}_${st}_${arm}_$(date +%s)"; }
      done
      continue
    fi
    return 1
  done
  return 1
}
build_p1() {  # build_p1 <stream>
  [ -f "$I1P1/I1_ORDER_GATE_$1.json" ] && python3 -c "import json,sys;sys.exit(0 if json.load(open('$I1P1/I1_ORDER_GATE_$1.json'))['pass'] else 1)" && return 0
  gpu_idle
  local t0=$(date +%s)
  python -B -m research_integration.port_5080.build_p1_laion1 --stream "$1" --output-root "$I1P1" --resume \
    > $P/logs/laion1_p1_$1.log 2>&1 || return 1
  echo "$1 $(( $(date +%s) - t0 ))" >> $D/stage2_p1_seconds.txt
}
dino() {  # dino <stream>
  [ -f "$DB0_OUT/dinov2_l14_lc/laion_c_i1/$1/05_sticker.npz" ] && return 0
  gpu_idle
  python -B -m research_integration.port_5080.dino_list_infer --list $P/p1_samples/laion1_$1.npz --name laion_c_i1/$1 \
    > $P/logs/laion1_dino_$1.log 2>&1
}
( while true; do echo "$(date '+%F %T') GPU $(nvidia-smi --query-gpu=temperature.gpu,memory.used,utilization.gpu,power.draw --format=csv,noheader)" >> "$CLOG"; sleep 600; done ) &
MON=$!; trap 'kill $MON 2>/dev/null' EXIT
mkdir -p "$D" "$I1W/DOCO_SM"
[ -f "$I1W/DOCO_SM/src_stats_ml.pt" ] || cp "$VRDD_5080_ROOT/work_laion/DOCO_SM/src_stats_ml.pt" "$I1W/DOCO_SM/src_stats_ml.pt"
log "SM15 STAGE 2 START"
T0=$(date +%s)

# ---------------- 3b smoke (Places365) ----------------
if [ ! -f $D/COST_ESTIMATE.json ]; then
  build_p1 places365 && mark smoke_P1_places365 PASS "order gate $I1P1/I1_ORDER_GATE_places365.json" \
    || { mark smoke_P1_places365 BLOCKED "see logs/laion1_p1_places365.log"; exit 1; }
  cp "$I1P1/I1_ORDER_GATE_places365.json" "$I1P1/P1_5080_MANIFEST_places365.json" $D/ 2>/dev/null
  gpu_idle
  ts=$(date +%s)
  VRDD_HARNESS=run_sm8 bash $P/run_stream_laion1.sh places365 A0 1 i1smoke 0 0 3 \
    && mark smoke_A0_parity PASS "3 batches, run_sm8 parity gate" || { mark smoke_A0_parity BLOCKED "see logs/laion1_i1smoke_places365_A0_s1_00.log"; exit 1; }
  echo "A0_3b $(( $(date +%s) - ts ))" > $D/smoke_seconds.txt
  for arm in PO_LR PO_LR_MLL2 PO_LR_ALL; do
    gpu_idle; ts=$(date +%s)
    VRDD_HARNESS=$(harness_for $arm) bash $P/run_stream_laion1.sh places365 $arm 1 i1smoke 0 0 1 \
      && mark smoke_$arm PASS "1 batch, batch-0 bootstrap gate" || { mark smoke_$arm BLOCKED "see logs/laion1_i1smoke_places365_${arm}_s1_00.log"; exit 1; }
    echo "${arm}_1b $(( $(date +%s) - ts ))" >> $D/smoke_seconds.txt
  done
  ts=$(date +%s)
  dino places365 && mark smoke_dino_places365 DONE "$(grep -i agree $P/logs/laion1_dino_places365.log | tail -1)" \
    || { mark smoke_dino_places365 BLOCKED "see logs/laion1_dino_places365.log"; exit 1; }
  echo "dino_places365_6dom $(( $(date +%s) - ts ))" >> $D/smoke_seconds.txt
  python -B - <<'EOF'
import json, glob, os, statistics as stt
from pathlib import Path
D = Path("research_integration/port_5080/PACE_FINAL/19_triade_fcs")
w3 = Path(os.environ["VRDD_5080_ROOT"]) / "work_laion/DOCO_SM/runs"
arm_s = {}
for arm in ("PO_LR", "PO_LR_MLL2", "PO_LR_ALL"):
    v = [json.load(open(f)).get("runtime_s") for f in glob.glob(str(w3 / f"*/*/{arm}/*/metrics.json"))]
    arm_s[arm] = stt.mean([x for x in v if x])
p1 = [int(l.split()[1]) for l in open(D / "stage2_p1_seconds.txt")]
p1_dom = sum(p1) / (6 * len(p1))
dt = json.load(open(Path(os.environ["DB0_OUT"]) / "dinov2_l14_lc/laion_c_i1/places365/TIMING.json"))
dino_dom = stt.mean(v["wall_s"] for v in dt.values() if isinstance(v, dict) and "wall_s" in v)
smoke = dict(l.split() for l in open(D / "smoke_seconds.txt"))
units = 6 * 6 * 3
tot = units * sum(arm_s.values()) + 36 * p1_dom + 36 * dino_dom
est = {"basis": "seconds per domain: harness arms = mean measured LAION-C int-3 runtime_s of the same arm on this 5080 (same "
                "pipeline, same 9,984 images per domain); P1 build and DINOv2 = measured on intensity-1 Places365 (smoke)",
       "s_per_domain": {"P1_build": p1_dom, "DINOv2": dino_dom, **arm_s},
       "units": {"harness_stream_domain_seed": units, "P1_domains": 36, "DINOv2_domains": 36},
       "smoke_wall_s": {k: int(v) for k, v in smoke.items()},
       "total_gpu_hours": tot / 3600, "already_done_hours_places365_p1_dino": (6 * p1_dom + 6 * dino_dom) / 3600,
       "limit_hours": 30, "within_limit": tot / 3600 <= 30}
(D / "COST_ESTIMATE.json").write_text(json.dumps(est, indent=1) + "\n")
print("COST", round(tot / 3600, 2), "h")
EOF
  commit "SM15 stage 2 (A15-L1): smoke (P1 places365 + order gate, A0 parity, 1-batch arms, DINOv2) and COST_ESTIMATE" \
    $D $P/sm15 $STATUS
fi
if ! python3 -c "import json,sys;sys.exit(0 if json.load(open('$D/COST_ESTIMATE.json'))['within_limit'] else 1)"; then
  mark cost STOP "estimate > 30 GPU h: report to the user"; log "SM15 STAGE 2 STOPPED (cost)"; exit 2
fi

# ---------------- 3c.1 P1 caches ----------------
for st in $STREAMS; do
  build_p1 $st && mark "P1_$st" PASS "order gate" || { mark "P1_$st" BLOCKED "see logs/laion1_p1_$st.log"; exit 1; }
  cp "$I1P1/I1_ORDER_GATE_$st.json" "$I1P1/P1_5080_MANIFEST_$st.json" $D/ 2>/dev/null
  commit "SM15 stage 2 (A15-L1): P1 intensity-1 cache $st (order gate PASS)" $D $STATUS
done
# ---------------- 3c.2 DINOv2 ----------------
for st in $STREAMS; do
  dino $st && mark "dino_$st" DONE "$(grep -i agree $P/logs/laion1_dino_$st.log | tail -1)" || { mark "dino_$st" BLOCKED "see logs/laion1_dino_$st.log"; exit 1; }
  cp "$DB0_OUT/dinov2_l14_lc/laion_c_i1/$st/TIMING.json" "$D/dino_TIMING_$st.json" 2>/dev/null
  commit "SM15 stage 2 (A15-L1): DINOv2-L lc intensity 1 $st" $D $STATUS
done
# ---------------- 3c.3 harness arms ----------------
BLK=0
for st in $STREAMS; do
  for spec in 1:L1_main 2:seed2_laion1 3:seed3_laion1; do
    IFS=: read -r sd tag <<< "$spec"
    for arm in PO_LR PO_LR_MLL2 PO_LR_ALL; do
      if run_stream "$st" "$arm" "$sd" "$tag"; then mark "run_${st}_${arm}_s${sd}" DONE "$tag"; else mark "run_${st}_${arm}_s${sd}" BLOCKED "see logs/laion1_${tag}_${st}_${arm}_s${sd}_*.log"; BLK=1; fi
      copy_small "$tag" "$st" "$arm"
    done
  done
  commit "SM15 stage 2 (A15-L1): harness PO_LR / PO_LR_MLL2 / PO_LR_ALL seeds 1-3, LAION-C int 1 $st" $P/sm15/runs $STATUS
done
log "SM15 stage 2 GPU hours ~ $(( ($(date +%s) - T0) / 3600 ))"
echo "$(( $(date +%s) - T0 ))" > $D/stage2_gpu_seconds.txt
# ---------------- 3d analysis ----------------
V=BLOCKED
if [ $BLK = 0 ]; then
  SM15_I1_RUNS=$I1W/DOCO_SM/runs SM15_I1_DINO=$DB0_OUT/dinov2_l14_lc/laion_c_i1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 \
    python -B -m research_integration.strong_method.sm15_fcs_analyze stage2 > $D/stage2.log 2>&1
  V=$(python3 -c "import json;print(json.load(open('$D/stage2_verdict.json'))['verdict'])" 2>/dev/null || echo FAILED)
fi
mark stage2_verdict "$V" "STAGE2.md"
commit "SM15 stage 2: $V" $D $STATUS
log "SM15 STAGE 2 DONE ($V)"
