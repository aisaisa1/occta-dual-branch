#!/usr/bin/env bash
# Closed-set (PROTOCOL_CLOSED C1): one harness arm over a whole stream on the 5080 (domains in order, resume-safe). Run from the repo root.
#   bash research_integration/port_5080/run_stream_linux.sh <stream> <arm> <seed> <tag> [first_domain] [last_domain]
set -euo pipefail
stream=$1; arm=$2; seed=$3; tag=$4; first=${5:-0}; last=${6:-14}
: "${VRDD_WORK_ROOT:?source env_5080.sh first}"
log=research_integration/port_5080/logs; mkdir -p "$log"
for i in $(seq "$first" "$last"); do
  if ls "$VRDD_WORK_ROOT"/DOCO_SM/runs/"$tag"/"$stream"/"$arm"/"$(printf %02d "$i")"_*/COMPLETE.json >/dev/null 2>&1; then continue; fi
  echo "$(date +%T) START $stream $arm s$seed $tag $i" | tee -a "$log/pipeline.txt"
  python -B -m research_integration.port_5080.run_sm_closed --stream "$stream" --run "$arm" --seed "$seed" --tag "$tag" \
    --domain-index "$i" > "$log/closed_${tag}_${stream}_${arm}_s${seed}_$(printf %02d "$i").log" 2>&1 \
    || { echo "$(date +%T) FAILED $stream $arm $i" | tee -a "$log/pipeline.txt"; exit 1; }
  tail -1 "$log/closed_${tag}_${stream}_${arm}_s${seed}_$(printf %02d "$i").log" | tee -a "$log/pipeline.txt"
done
