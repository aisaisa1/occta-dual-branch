#!/usr/bin/env bash
# PART 18 section 2 full accuracy runs (A18): B1 (IN-C sev 5 s1) then B2 (LAION-C int 3 s1), 6 OOD streams, native, wrapped
# runner (k2_plugin/launch.py, resume-safe per stream, OOM retry once). One GPU job at a time. Small per-domain JSONs are
# copied to BASELINES_18/runs/ and committed + pushed per (bench, method). BLOCKED -> logged, next method.
set -uo pipefail
cd "$(dirname "$0")/../../.."
source research_integration/port_5080/online/env_p11.sh
export K2P_ROOT=$VRDD_5080_ROOT/BASELINES_18
OUT=research_integration/port_5080/BASELINES_18
LOG=$OUT/acc18.log
for bench in ${BENCHES:-imagenet_c laion_c}; do
  for m in ${METHODS:-source tent eata eatacome sar sarcome dpcore stamp cotta}; do
    n=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)
    echo -e "$(date '+%F %T')\tSTART\t$bench\t$m\tother_compute_procs=$n" >> $LOG
    if [ "$m" = cotta ]; then  # plain OOMs at 16 GB (smoke18.log): one plain attempt (places365) recorded, then GC
      python -B research_integration/port_5080/k2_plugin/launch.py --bench $bench --methods $m --datasets places365 --root runs_plain >> $LOG 2>&1
      echo -e "$(date '+%F %T')	PLAIN	$bench	$m	rc=$?" >> $LOG
      python -B research_integration/port_5080/k2_plugin/launch.py --gc --bench $bench --methods $m --root runs >> $LOG 2>&1; rc=$?
    else
      python -B research_integration/port_5080/k2_plugin/launch.py --bench $bench --methods $m --root runs >> $LOG 2>&1; rc=$?
    fi
    echo -e "$(date '+%F %T')\tEND\t$bench\t$m\trc=$rc" >> $LOG
    for d in $K2P_ROOT/runs/$bench/$m/s1/*/; do
      ds=$(basename $d); dst=$OUT/runs/$bench/$m/$ds; mkdir -p $dst
      cp $d/*.json $dst/ 2>/dev/null; cp $d/*.txt $dst/ 2>/dev/null || true
    done
    git add -f $OUT/runs/$bench/$m $LOG
    git commit -qm "PART 18 (A18): native $m $bench seed 1 (rc=$rc)

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" && { git push -q origin setup-5080 || echo "push failed" >> $LOG; }
  done
done
echo -e "$(date '+%F %T')\tACC18 DONE" >> $LOG
