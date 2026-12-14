#!/usr/bin/env bash
# PART 8: DINOv2-L lc logits for the E5A samples missing from the r 0.50 files (drop_last remainders) + D1 re-inference
# (256 reused samples, domain 00 of r 0.10, per stream). New root 05_unknown_ratio/dino_e5 (DB0_OUT overridden): no existing
# DINO file is touched. One GPU job of ours; shares only while the total stays < 14 GiB.
set -uo pipefail
: "${VRDD_5080_ROOT:?source research_integration/port_5080/env_5080.sh first}"
L=research_integration/port_5080/logs; T=$L/pace_e5a_dino.txt; U=$VRDD_5080_ROOT/PACE_FINAL_EXPERIMENTS/05_unknown_ratio
say() { echo "$(date '+%F %T') $*" | tee -a "$T"; }
wait_gpu() { while :; do u=$(nvidia-smi --query-compute-apps=used_memory --format=csv,noheader,nounits | awk '{s+=$1} END {print s+0}');
  [ "$u" -eq 0 ] && return 0; [ $((u + 3500)) -lt 14336 ] && { say "GPU SHARED ($u MiB)"; return 0; }; sleep 300; done; }
say "start"
for st in places365 textures inaturalist sun ssb_hard ninco; do
  for job in "d1 $U/dino_e5/lists/d1_$st.npz" "r010 $U/dino_e5/lists/r010_${st}_missing.npz" "r025 $U/dino_e5/lists/r025_${st}_missing.npz"; do
    set -- $job; wait_gpu
    DB0_OUT=$U/dino_e5 python -B -m research_integration.port_5080.dino_list_infer --list "$2" --name "$1/$st" > $L/e5a_dino_${1}_$st.log 2>&1 \
      || { say "BLOCKED $1 $st"; tail -3 $L/e5a_dino_${1}_$st.log | tee -a "$T"; continue; }
    say "DONE $1 $st"
  done
done
say "COMPLETE"
