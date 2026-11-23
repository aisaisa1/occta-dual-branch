#!/usr/bin/env bash
# F + K2 + DINOv2 on the 5080: Table 1 (ImageNet-C, 6 OOD streams, 3 seeds), Table 3 (closed-set), ablation. One GPU job at a
# time; waits while the GPU is busy; never kills other processes; resume-safe (complete domains are skipped).
#   bash research_integration/port_5080/fk2d_chain.sh inventory          # CPU only
#   nohup bash research_integration/port_5080/fk2d_chain.sh gpu > research_integration/port_5080/logs/fk2d_gpu.out 2>&1 &
#   bash research_integration/port_5080/fk2d_chain.sh tables             # CPU only
set -euo pipefail
stage=$1
: "${VRDD_WORK_ROOT:?source research_integration/port_5080/env_5080.sh first}"
L=research_integration/port_5080/logs; mkdir -p "$L"; T=$L/fk2d_chain.txt
STREAMS="places365 textures inaturalist sun ssb_hard ninco"
case "$stage" in
  inventory)
    python -B -m research_integration.port_5080.fk2d_inventory | tee "$L/fk2d_inventory.txt" ;;
  gpu)
    while nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q .; do echo "$(date +%T) GPU busy, waiting" >> "$T"; sleep 300; done
    for st in $STREAMS; do
      man="$(dirname "$VRDD_P1_ROOT")/P1_5080_MANIFEST_${st}.json"
      if ! python -c "import json,sys; sys.exit(0 if json.load(open('$man')).get('result',{}).get('status')=='COMPLETE' else 1)" 2>/dev/null; then
        echo "$(date +%T) BUILD_P1 $st" | tee -a "$T"
        python -B -m research_integration.port_5080.build_p1 --stream "$st" --output-root "$(dirname "$VRDD_P1_ROOT")" --resume \
          > "$L/fk2d_build_p1_${st}.log" 2>&1 || { echo "$(date +%T) FAILED build_p1 $st" | tee -a "$T"; tail -5 "$L/fk2d_build_p1_${st}.log" | tee -a "$T"; exit 1; }
      fi
      for spec in "PO_LR 1 main" "PO_LR 2 seed2" "PO_LR 3 seed3" "A0 2 seed2" "A0 3 seed3"; do
        set -- $spec
        echo "$(date +%T) START $st $1 s$2" | tee -a "$T"
        bash research_integration/port_5080/run_stream_linux.sh "$st" "$1" "$2" "$3" \
          || { echo "$(date +%T) FAILED $st $1 s$2" | tee -a "$T"; exit 1; }
      done
      python -B -m research_integration.port_5080.dino_list_infer --list "research_integration/port_5080/p1_samples/${st}.npz" --name "$st" \
        2>&1 | tee -a "$T" || { echo "$(date +%T) FAILED dino $st" | tee -a "$T"; exit 1; }
      echo "$(date +%T) STREAM DONE $st" | tee -a "$T"
    done
    python -B -m research_integration.port_5080.dino_list_infer --list research_integration/port_5080/p1_samples/closed_imagenet_c.npz --name closed \
      2>&1 | tee -a "$T" || { echo "$(date +%T) FAILED dino closed" | tee -a "$T"; exit 1; }
    echo "$(date +%T) GPU COMPLETE" | tee -a "$T" ;;
  tables)
    PYTHONIOENCODING=utf-8 python -B -m research_integration.port_5080.tables_fk2d > research_integration/port_5080/TABLES_FK2D_5080.md
    tail -40 research_integration/port_5080/TABLES_FK2D_5080.md ;;
  *) echo "unknown stage $stage"; exit 2 ;;
esac
