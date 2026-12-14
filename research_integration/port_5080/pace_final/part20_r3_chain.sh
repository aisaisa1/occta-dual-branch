#!/usr/bin/env bash
# PART 20 closed-set R3 (GPU, amendment_A20_closed_resize). Waits for an idle GPU; resume-safe; stops at the first failed gate.
set -euo pipefail
cd "$(dirname "$0")/../../.."
source research_integration/port_5080/online/env_p11.sh
P=research_integration/port_5080; BASE=$VRDD_5080_ROOT/work_closed_p3_resize; OLD=$VRDD_5080_ROOT/work_closed_p3
L=$P/PACE_FINAL/20_part20/logs/r3; mkdir -p "$BASE" "$L"; T=$L/chain.txt
DSETS="imagenet_a imagenet_r imagenet_sketch"
say() { echo "$(date '+%F %T') $*" | tee -a "$T"; }
idle() { while [ "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)" -ne 0 ]; do sleep 5; done; }
W="python -B -m research_integration.port_5080.pace_final.part20_closed_r3"
sha() { python -c "import glob,json,sys; print(json.load(open(glob.glob(sys.argv[1]+'/P1/places365/domains/*/metrics.json')[0]))['logits_sha256'])" "$1"; }
say "R3 start"
# G0: the wrapper with the old crop reproduces the Part 3 IN-A cache bitwise
if [ ! -f "$BASE/G0.ok" ]; then
  idle; rm -rf "$BASE/G0crop"
  R3_GEO=crop $W build_p1_closed_p3 --dataset imagenet_a --output-root "$BASE/G0crop" > "$L/G0.log" 2>&1 || { say "G0 FAIL run"; tail -5 "$L/G0.log"; exit 1; }
  [ "$(sha "$BASE/G0crop")" = "$(sha "$OLD/P1CLOSED_imagenet_a")" ] || { say "G0 FAIL sha"; exit 1; }
  touch "$BASE/G0.ok"; say "G0 PASS (old crop bitwise equal)"
fi
for ds in $DSETS; do  # G1: source = R1 (Resize + P1), |diff| <= 0.05
  s=$BASE/P1CLOSED_SOURCE_$ds
  [ -f "$s/SOURCE_MANIFEST.json" ] || { idle; rm -rf "$s"; $W closed_source_p3 --dataset $ds --output-root "$s" > "$L/source_$ds.log" 2>&1 || { say "FAIL source $ds"; tail -5 "$L/source_$ds.log"; exit 1; }; }
  python - "$s" $ds <<'PY' | tee -a "$T"
import json, sys
a = 100 * json.load(open(sys.argv[1] + "/SOURCE_MANIFEST.json"))["mean_acc"]
r = json.load(open("research_integration/port_5080/PACE_FINAL/20_part20/closed_r1.json"))["acc"][sys.argv[2] + "|resize|P1"]
ok = abs(a - r) <= 0.05
print(f"G1 {sys.argv[2]} source {a:.2f} vs R1 {r:.2f} {'PASS' if ok else 'FAIL'}"); sys.exit(not ok)
PY
done
for ds in $DSETS; do  # DOCO+P1 cache (= seed 1)
  o=$BASE/P1CLOSED_$ds
  python -c "import json,sys; sys.exit(0 if json.load(open('$o/P1_5080_MANIFEST_places365.json'))['result']['status'] in ('COMPLETE','SKIPPED_COMPLETE') else 1)" 2>/dev/null \
    || { idle; $W build_p1_closed_p3 --dataset $ds --output-root "$o" --resume > "$L/build_$ds.log" 2>&1 || { say "FAIL build $ds"; tail -5 "$L/build_$ds.log"; exit 1; }; }
  say "CACHE $ds"
done
arm() {  # ds arm seed tag
  local w=$BASE/$1 d lg="$L/${1}_${2}_s$3.log"; d=$w/DOCO_SM/runs/$4/places365/$2/00_$1
  [ -f "$d/COMPLETE.json" ] && return 0
  [ -d "$d" ] && { mkdir -p "$w/failures"; mv "$d" "$w/failures/$2_s$3_$(date +%s)"; }
  idle
  VRDD_P1_ROOT="$BASE/P1CLOSED_$1/P1" VRDD_WORK_ROOT="$w" $W run_sm_closed_p3 --dataset $1 --run $2 --seed $3 --tag $4 --domain-index 0 > "$lg" 2>&1 \
    || { say "FAIL $1 $2 s$3"; tail -5 "$lg"; return 1; }
  python -c "import json,sys; c=json.load(open('$d/COMPLETE.json')); s=json.load(open('$d/run_state.json')); sys.exit(0 if c['complete'] and s['status']=='COMPLETE' and s['gates']['batches']==79 else 1)" \
    || { say "INCOMPLETE $1 $2 s$3"; return 1; }
  say "DONE $1 $2 s$3"
}
for ds in $DSETS; do arm $ds A0 1 main; done  # G2: harness A0 seed 1 bitwise equal to the cache on all 79 batches (checked by run_sm8)
say "G2 PASS"
for ds in $DSETS; do
  arm $ds PO_LR 1 main
  for sd in 2 3; do arm $ds A0 $sd seed$sd; arm $ds PO_LR $sd seed$sd; done
done
say "R3 GPU COMPLETE"
