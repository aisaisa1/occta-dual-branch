#!/usr/bin/env bash
# PART 7 (amendment A7): E5A r 0.75 / 0.90, non-native (E5.rule_gt_0_5: known reduced, unknown 5000), IN-C, seed 1, 6 OOD
# streams, arms A0 (= the DOCO+P1 cache of the new list) and PO_LR. Logic copied from pace_tier2.sh (run_exp / gate0 /
# wait_gpu; that file is unchanged). Differences: a GPU smoke first (places365, both ratios: P1 COMPLETE + PO_LR domain 0
# batch 0 == P1 cache), and a failing stream is BLOCKED while the next stream / ratio continues.
# Resume-safe; one GPU job of ours at a time; shares the GPU only while the total stays < 14 GiB; never touches other jobs.
#   nohup bash research_integration/port_5080/pace_e5_high.sh > research_integration/port_5080/logs/pace_e5_high.out 2>&1 &
set -uo pipefail
: "${VRDD_5080_ROOT:?source research_integration/port_5080/env_5080.sh first}"
L=research_integration/port_5080/logs; T=$L/pace_e5_high.txt; E=$VRDD_5080_ROOT/PACE_FINAL_EXPERIMENTS
say() { echo "$(date '+%F %T') $*" | tee -a "$T"; }
OWN_PEAK_MIB=6500; LIMIT_MIB=14336
BMOD=research_integration.port_5080.pace_final.build_p1_e5; WMOD=research_integration.port_5080.pace_final.run_sm_e5
wait_gpu() {
  while :; do
    local used; used=$(nvidia-smi --query-compute-apps=used_memory --format=csv,noheader,nounits | awk '{s+=$1} END {print s+0}')
    [ "$used" -eq 0 ] && return 0
    if [ $((used + OWN_PEAK_MIB)) -lt "$LIMIT_MIB" ]; then say "GPU SHARED (${used} MiB used by others; timing not used for cost)"; return 0; fi
    sleep 300
  done
}
gate0() {  # p1root workroot stream min_complete
  python - "$@" <<'EOF'
import json, sys
from pathlib import Path
import numpy as np
p1, work, st, need = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], int(sys.argv[4])
r = np.load(next((p1 / st / "domains").glob("00_*")) / "samples.npz")
d = work / "DOCO_SM/runs/main" / st / "PO_LR"
z = np.load(next(d.glob("00_*")) / "outputs.npz")
ok = bool(np.array_equal(z["logits"][:64], r["logits"][:64].astype(z["logits"].dtype)) and np.array_equal(z["used"][:64], r["native_routing_mask"].astype(bool)[:64]))
n = sum((x / "COMPLETE.json").is_file() for x in d.iterdir() if x.is_dir())
print("BATCH0", json.dumps({"p1": str(p1), "stream": st, "equal_P1": ok, "complete_domains": n}))
sys.exit(0 if ok and n >= need else 1)
EOF
}
p1_build() {  # rk stream
  local rk=$1 st=$2 p1=$E/05_unknown_ratio/P1_$1
  python -c "import json,sys; sys.exit(0 if json.load(open('$p1/P1_5080_MANIFEST_$st.json'))['result']['status']=='COMPLETE' else 1)" 2>/dev/null && return 0
  wait_gpu; say "START P1 E5A_$rk $st"
  python -B -m $BMOD --ratio "$rk" --stream "$st" --output-root "$p1" --resume > "$L/tier2_p1_E5A_${rk}_$st.log" 2>&1 \
    || { say "BLOCKED P1 E5A_$rk $st"; tail -3 "$L/tier2_p1_E5A_${rk}_$st.log" | tee -a "$T"; return 1; }
  say "DONE P1 E5A_$rk $st $(tail -1 "$L/tier2_p1_E5A_${rk}_$st.log")"
}
po_lr() {  # rk stream domain
  local rk=$1 st=$2 i=$3 work=$E/05_unknown_ratio/work_$1 lg
  ls "$work"/DOCO_SM/runs/main/"$st"/PO_LR/"$(printf %02d "$i")"_*/COMPLETE.json >/dev/null 2>&1 && return 0
  wait_gpu; lg="$L/tier2_E5A_${rk}_${st}_PO_LR_$(printf %02d "$i").log"
  VRDD_P1_ROOT="$E/05_unknown_ratio/P1_$rk/P1" VRDD_WORK_ROOT="$work" python -B -m $WMOD --ratio "$rk" --stream "$st" --run PO_LR \
    --domain-index "$i" > "$lg" 2>&1 || { say "BLOCKED PO_LR E5A_$rk $st $i"; tail -3 "$lg" | tee -a "$T"; return 1; }
}
say "E5 HIGH start"
for rk in r075 r090; do   # GPU smoke
  { p1_build $rk places365 && po_lr $rk places365 0 && gate0 "$E/05_unknown_ratio/P1_$rk/P1" "$E/05_unknown_ratio/work_$rk" places365 1 | tee -a "$T"; } \
    || { say "HARD FAIL GPU smoke $rk"; exit 1; }
  say "SMOKE PASS $rk"
done
for rk in r075 r090; do
  for st in places365 textures inaturalist sun ssb_hard ninco; do
    ok=1
    p1_build $rk $st || ok=0
    if [ $ok -eq 1 ]; then for i in $(seq 0 14); do po_lr $rk $st "$i" || { ok=0; break; }; done; fi
    if [ $ok -eq 1 ]; then gate0 "$E/05_unknown_ratio/P1_$rk/P1" "$E/05_unknown_ratio/work_$rk" "$st" 15 | tee -a "$T" || ok=0; fi
    if [ $ok -eq 1 ]; then say "DONE E5A_$rk $st"; else say "BLOCKED E5A_$rk $st (next stream continues)"; fi
  done
done
say "E5 HIGH GPU COMPLETE"
