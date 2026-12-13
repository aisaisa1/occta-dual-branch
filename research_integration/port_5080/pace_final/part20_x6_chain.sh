#!/usr/bin/env bash
# PART 20 X6 (GPU): E5A unknown ratio, seeds 2 and 3, r in {0.10, 0.25, 0.75, 0.90} (A7 for r > 0.5), IN-C, 6 OOD streams.
# Same lists as seed 1 (05_unknown_ratio/P1_<rk>/P1: samples.npz per domain), harness run_sm_e5 with --tag seed<k> --seed k
# (prompt init follows the seed). Arms A0 (DOCO+P1) and PO_LR (F), domain by domain (each domain continues its own boundary).
# Order = §5 sacrifice order reversed: r010, r025, r075, r090. Resume-safe; one GPU job at a time; a failing stream is BLOCKED
# and the next continues.
set -uo pipefail
cd "$(dirname "$0")/../../.."
source research_integration/port_5080/online/env_p11.sh
E=$VRDD_5080_ROOT/PACE_FINAL_EXPERIMENTS/05_unknown_ratio
L=research_integration/port_5080/PACE_FINAL/22_ratio_seeds/logs; mkdir -p $L; T=$L/x6_chain.txt
say() { echo "$(date '+%F %T') $*" | tee -a "$T"; }
idle() { while [ "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)" -ne 0 ]; do sleep 30; done; }
run() {  # rk stream arm seed i
  local rk=$1 st=$2 arm=$3 sd=$4 i=$5 w=$E/work_$1 lg
  ls "$w"/DOCO_SM/runs/seed$sd/"$st"/"$arm"/"$(printf %02d "$i")"_*/COMPLETE.json >/dev/null 2>&1 && return 0
  # an unfinished dir of a crashed attempt -> failures (never deleted)
  for d in "$w"/DOCO_SM/runs/seed$sd/"$st"/"$arm"/"$(printf %02d "$i")"_*; do
    [ -d "$d" ] && { mkdir -p "$w/DOCO_SM/failures"; mv "$d" "$w/DOCO_SM/failures/$(basename "$d")_seed${sd}_${st}_${arm}_$(date +%s)"; }
  done
  idle; lg="$L/${rk}_${st}_${arm}_s${sd}_$(printf %02d "$i").log"
  VRDD_P1_ROOT="$E/P1_$rk/P1" VRDD_WORK_ROOT="$w" python -B -m research_integration.port_5080.pace_final.run_sm_e5 --ratio "$rk" \
    --stream "$st" --run "$arm" --domain-index "$i" --tag seed$sd --seed $sd > "$lg" 2>&1 || { say "FAIL $rk $st $arm s$sd $i"; tail -3 "$lg" | tee -a "$T"; return 1; }
}
say "X6 start"
for rk in ${RATIOS:-r010 r025 r075 r090}; do
  for sd in 2 3; do
    for st in places365 textures inaturalist sun ssb_hard ninco; do
      ok=1
      for arm in A0 PO_LR; do
        for i in $(seq 0 14); do run $rk $st $arm $sd $i || { ok=0; break; }; done
        [ $ok -eq 1 ] || break
      done
      if [ $ok -eq 1 ]; then say "DONE $rk s$sd $st"; else say "BLOCKED $rk s$sd $st"; fi
    done
  done
done
say "X6 GPU COMPLETE"
