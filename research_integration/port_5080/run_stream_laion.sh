#!/usr/bin/env bash
# LAION-C: one harness arm over a whole stream on the 5080 (6 domains in order, resume-safe). Run from the repo root.
#   bash research_integration/port_5080/run_stream_laion.sh <stream> <arm> <seed> <tag> [first_domain] [last_domain] [batches]
set -euo pipefail
stream=$1; arm=$2; seed=$3; tag=$4; first=${5:-0}; last=${6:-5}; nb=${7:-}
: "${VRDD_5080_ROOT:?source env_5080.sh first}"
export VRDD_P1_ROOT="${VRDD_LAION_P1_ROOT:-$VRDD_5080_ROOT/LAION_P1/P1}"
export VRDD_WORK_ROOT="${VRDD_LAION_WORK_ROOT:-$VRDD_5080_ROOT/work_laion}"
case "$VRDD_WORK_ROOT$VRDD_P1_ROOT" in *data_recovery*) echo "LAION root on the read-only SSD: refuse"; exit 1;; esac
log=research_integration/port_5080/logs; mkdir -p "$log"
for i in $(seq "$first" "$last"); do
  if ls "$VRDD_WORK_ROOT"/DOCO_SM/runs/"$tag"/"$stream"/"$arm"/"$(printf %02d "$i")"_*/COMPLETE.json >/dev/null 2>&1; then continue; fi
  echo "$(date +%T) START laion $stream $arm s$seed $tag $i" | tee -a "$log/pipeline.txt"
  python -B -m research_integration.port_5080.run_sm_laion_linux --stream "$stream" --run "$arm" --seed "$seed" --tag "$tag" \
    --domain-index "$i" ${nb:+--batches "$nb"} > "$log/laion_${tag}_${stream}_${arm}_s${seed}_$(printf %02d "$i").log" 2>&1 \
    || { echo "$(date +%T) FAILED laion $stream $arm $i" | tee -a "$log/pipeline.txt"; exit 1; }
  tail -1 "$log/laion_${tag}_${stream}_${arm}_s${seed}_$(printf %02d "$i").log" | tee -a "$log/pipeline.txt"
done
