#!/usr/bin/env bash
# PART 21 queue (CPU only, one process, nice 19, 2 threads). Starts after the PART 20 X6 CPU replay has ended (END x6 rc= in its chain log).
# Resume-safe: unit checkpoints + .done markers. Commits and pushes each stage to part21-theory only.
#   setsid nohup bash research_integration/port_5080/pace_final/part21_chain.sh > /dev/null 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/../../.."
[ "$(git branch --show-current)" = part21-theory ] || exit 1
mkdir -p research_integration/port_5080/PACE_FINAL/21_theory/logs; exec 9> research_integration/port_5080/PACE_FINAL/21_theory/logs/chain.lock || exit 1
flock -n 9 || exit 1
M=/home/aisya/work/occta-dual-branch/research_integration/port_5080
source $M/online/env_p11.sh
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
O=research_integration/port_5080/PACE_FINAL/21_theory; L=$O/logs; mkdir -p $L
log() { echo "$(date '+%F %T') $*" >> $L/chain.txt; }
gate() {  # section 1: load and timing check before every stage
  while :; do
    l=$(cut -d' ' -f1 /proc/loadavg); n=$(nproc --all)  # plain nproc obeys OMP_NUM_THREADS
    if ps -eo args | grep -E '[p]ython.*(efficien|timing|bench)' > /dev/null; then log "WAIT timing job"; sleep 600; continue; fi
    awk -v l=$l -v n=$n 'BEGIN{exit !(l > n - 2)}' && { log "WAIT load $l nproc $n"; sleep 600; continue; }
    break
  done
}
log "QUEUED (pid $$), waiting for PART 20 X6 replay"
until grep -q 'END x6 rc=' $M/PACE_FINAL/20_part20/logs/cpu_chain.txt; do sleep 60; done
log "X6 replay ended: $(grep 'END x6 rc=' $M/PACE_FINAL/20_part20/logs/cpu_chain.txt | tail -1)"
for s in ${STAGES:-s0 c1 c2 c3 c7 c4 c5 c6 c8 c9}; do
  [ -f $L/$s.done ] && continue
  gate; log "START $s load $(cut -d' ' -f1-3 /proc/loadavg) head $(git rev-parse --short HEAD)"
  nice -n 19 python -B -m research_integration.port_5080.pace_final.part21_theory $s > $L/$s.log 2>&1
  rc=$?; [ $rc -eq 0 ] && { touch $L/$s.done; st=COMPLETE; } || st=FAILED
  log "END $s rc=$rc $st load $(cut -d' ' -f1-3 /proc/loadavg)"
  git add $O && git commit -qm "PART 21 stage $s: $st

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
  for i in 1 2 3 4; do git push -q origin part21-theory 2>> $L/push.err && break; sleep $((i * 10)); done
  log "COMMIT $s $(git rev-parse --short HEAD)"
done
log "PART 21 CHAIN DONE"
