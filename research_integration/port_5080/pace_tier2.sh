#!/usr/bin/env bash
# PACE final GPU tier 2 (exploratory, seed 1; frozen_config.yaml budget): E5A r 0.10 / 0.25 and E10 S1 (reversed order), IN-C,
# 6 OOD streams, arms A0 (= the DOCO+P1 cache of the new list / order) and PO_LR. Resume-safe; one GPU job of ours at a time;
# shares the GPU with other users' jobs only while the total stays < 14 GiB; never touches other jobs.
#   nohup bash research_integration/port_5080/pace_tier2.sh > research_integration/port_5080/logs/pace_tier2.out 2>&1 &
# Gates: P1 build status COMPLETE (archived runtime count/parity gates); PO_LR batch 0 (logits, routing) == the new P1 cache.
set -uo pipefail
: "${VRDD_5080_ROOT:?source research_integration/port_5080/env_5080.sh first}"
L=research_integration/port_5080/logs; T=$L/pace_tier2.txt; E=$VRDD_5080_ROOT/PACE_FINAL_EXPERIMENTS
say() { echo "$(date '+%F %T') $*" | tee -a "$T"; }
OWN_PEAK_MIB=6500; LIMIT_MIB=14336
wait_gpu() {
  while :; do
    local used; used=$(nvidia-smi --query-compute-apps=used_memory --format=csv,noheader,nounits | awk '{s+=$1} END {print s+0}')
    [ "$used" -eq 0 ] && return 0
    if [ $((used + OWN_PEAK_MIB)) -lt "$LIMIT_MIB" ]; then say "GPU SHARED (${used} MiB used by others; timing not used for cost)"; return 0; fi
    sleep 300
  done
}
gate0() {  # p1root workroot stream
  python - "$@" <<'EOF'
import json, sys
from pathlib import Path
import numpy as np
p1, work, st = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
r = np.load(next((p1 / st / "domains").glob("00_*")) / "samples.npz")
d = work / "DOCO_SM/runs/main" / st / "PO_LR"
z = np.load(next(d.glob("00_*")) / "outputs.npz")
ok = bool(np.array_equal(z["logits"][:64], r["logits"][:64].astype(z["logits"].dtype)) and np.array_equal(z["used"][:64], r["native_routing_mask"].astype(bool)[:64]))
n = sum((x / "COMPLETE.json").is_file() for x in d.iterdir() if x.is_dir())
print("BATCH0", json.dumps({"p1": str(p1), "stream": st, "equal_P1": ok, "complete_domains": n}))
sys.exit(0 if ok and n == 15 else 1)
EOF
}
run_exp() {  # tag p1root workroot builder_module wrapper_module [builder args...]
  local tag=$1 p1=$2 work=$3 bmod=$4 wmod=$5; shift 5
  for st in places365 textures inaturalist sun ssb_hard ninco; do
    if ! python -c "import json,sys; sys.exit(0 if json.load(open('$p1/P1_5080_MANIFEST_$st.json'))['result']['status']=='COMPLETE' else 1)" 2>/dev/null; then
      wait_gpu; say "START P1 $tag $st"
      python -B -m "$bmod" "$@" --stream "$st" --output-root "$p1" --resume > "$L/tier2_p1_${tag}_$st.log" 2>&1 \
        || { say "BLOCKED P1 $tag $st"; tail -3 "$L/tier2_p1_${tag}_$st.log" | tee -a "$T"; return 1; }
      say "DONE P1 $tag $st $(tail -1 "$L/tier2_p1_${tag}_$st.log")"
    fi
    for i in $(seq 0 14); do
      ls "$work"/DOCO_SM/runs/main/"$st"/PO_LR/"$(printf %02d "$i")"_*/COMPLETE.json >/dev/null 2>&1 && continue
      wait_gpu
      VRDD_P1_ROOT="$p1/P1" VRDD_WORK_ROOT="$work" python -B -m "$wmod" "$@" --stream "$st" --run PO_LR --domain-index "$i" \
        > "$L/tier2_${tag}_${st}_PO_LR_$(printf %02d "$i").log" 2>&1 \
        || { say "BLOCKED PO_LR $tag $st $i"; tail -3 "$L/tier2_${tag}_${st}_PO_LR_$(printf %02d "$i").log" | tee -a "$T"; return 1; }
    done
    gate0 "$p1/P1" "$work" "$st" | tee -a "$T" || { say "GATE FAIL $tag $st"; return 1; }
    say "DONE $tag $st"
  done
}
say "TIER2 start"
for rk in r010 r025; do
  run_exp "E5A_$rk" "$E/05_unknown_ratio/P1_$rk" "$E/05_unknown_ratio/work_$rk" \
    research_integration.port_5080.pace_final.build_p1_e5 research_integration.port_5080.pace_final.run_sm_e5 --ratio "$rk" \
    || say "E5A $rk BLOCKED (other tier-2 experiments continue)"
done
run_exp "E10_S1" "$E/10_continual/P1_S1" "$E/10_continual/work_S1" \
  research_integration.port_5080.pace_final.build_p1_e10 research_integration.port_5080.pace_final.run_sm_e10 \
  || say "E10 S1 BLOCKED"
say "TIER2 GPU COMPLETE"
