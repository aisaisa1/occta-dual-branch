#!/usr/bin/env bash
# Part 2 on the 5080: Table 2 (LAION-C, 6 OOD-L streams x 6 corruptions, seeds 1-3) + TRIADE rows (PO_LR_ALL) for Table 1 and 2,
# + measured efficiency. One GPU job at a time; waits while the GPU is busy; never kills other processes; resume-safe.
#   bash research_integration/port_5080/part2_chain.sh inventory      # CPU only
#   nohup bash research_integration/port_5080/part2_chain.sh gpu > research_integration/port_5080/logs/part2_gpu.out 2>&1 &
#   bash research_integration/port_5080/part2_chain.sh tables         # CPU only
set -euo pipefail
stage=$1
: "${VRDD_WORK_ROOT:?source research_integration/port_5080/env_5080.sh first}"; : "${VRDD_5080_ROOT:?set VRDD_5080_ROOT}"
L=research_integration/port_5080/logs; mkdir -p "$L"; T=$L/part2_chain.txt
STREAMS="places365 textures inaturalist sun ssb_hard ninco"
LP1OUT="$VRDD_5080_ROOT/LAION_P1"
case "$LP1OUT" in /mnt/data_recovery*) echo "LAION root on the read-only SSD: refuse"; exit 1;; esac
say() { echo "$(date '+%F %T') $*" | tee -a "$T"; }
case "$stage" in
  inventory)
    python -B -m research_integration.port_5080.part2_inventory | tee "$L/part2_inventory.txt" ;;
  gpu)
    while nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q .; do echo "$(date +%T) GPU busy, waiting" >> "$T"; sleep 300; done
    mkdir -p "$LP1OUT" "$VRDD_5080_ROOT/work_laion"
    # ---- A. LAION-C
    for st in $STREAMS; do
      man="$LP1OUT/P1_5080_MANIFEST_${st}.json"
      if ! python -c "import json,sys; sys.exit(0 if json.load(open('$man')).get('result',{}).get('status')=='COMPLETE' else 1)" 2>/dev/null; then
        say "BUILD_P1_LAION $st"
        python -B -m research_integration.port_5080.build_p1_laion --stream "$st" --output-root "$LP1OUT" --resume \
          > "$L/laion_build_p1_${st}.log" 2>&1 || { say "FAILED build_p1_laion $st"; tail -5 "$L/laion_build_p1_${st}.log" | tee -a "$T"; exit 1; }
      fi
      rc=0; python -B -m research_integration.port_5080.laion_compare --stream "$st" --out "$L/laion_parity_${st}.json" > "$L/laion_parity_${st}.txt" 2>&1 || rc=$?
      tail -1 "$L/laion_parity_${st}.txt" | tee -a "$T"
      if [ "$rc" = 2 ] && [ "${LAION_SANITY_REPORT_ONLY:-0}" = 1 ]; then
        say "SANITY FAIL $st reported only (PROTOCOL_LAION amendment L5), continuing"
      else
        [ "$rc" = 0 ] || { say "BLOCKED LAION P1 cross-machine parity $st (exit $rc)"; exit 1; }
      fi
      if [ "$st" = places365 ]; then  # harness gate: A0 seed 1 reproduces the 5080 LAION P1 cache bitwise (3 batches)
        bash research_integration/port_5080/run_stream_laion.sh places365 A0 1 L_smoke 0 0 3 || { say "FAILED LAION A0 harness parity smoke"; exit 1; }
        say "LAION A0 harness parity smoke PASS"
      fi
      for spec in "PO_LR 1 L_main" "PO_LR_ALL 1 L_main" "PO_LR 2 seed2_laion" "PO_LR_ALL 2 seed2_laion" "A0 2 seed2_laion" \
                  "PO_LR 3 seed3_laion" "PO_LR_ALL 3 seed3_laion" "A0 3 seed3_laion"; do
        set -- $spec
        say "START laion $st $1 s$2"
        bash research_integration/port_5080/run_stream_laion.sh "$st" "$1" "$2" "$3" || { say "FAILED laion $st $1 s$2"; exit 1; }
      done
      python -B -m research_integration.port_5080.dino_list_infer --list "research_integration/port_5080/p1_samples/laion_${st}.npz" \
        --name "laion_c/$st" --ref "research_integration/port_5080/laion_ref/dino_${st}_00_first256.npz" 2>&1 | tee -a "$T" \
        || { say "FAILED dino laion $st"; exit 1; }
      say "LAION STREAM DONE $st"
    done
    say "LAION COMPLETE"
    # ---- B. ImageNet-C PO_LR_ALL seeds 1-3 (TRIADE rows of Table 1)
    for st in $STREAMS; do
      for spec in "1 main" "2 seed2" "3 seed3"; do
        set -- $spec
        say "START inc $st PO_LR_ALL s$1"
        bash research_integration/port_5080/run_stream_linux.sh "$st" PO_LR_ALL "$1" "$2" || { say "FAILED inc $st PO_LR_ALL s$1"; exit 1; }
      done
    done
    say "GPU COMPLETE" ;;
  tables)
    PYTHONIOENCODING=utf-8 python -B -m research_integration.port_5080.tables_part2 > research_integration/port_5080/TABLES_PART2_5080.md
    tail -60 research_integration/port_5080/TABLES_PART2_5080.md ;;
  *) echo "unknown stage $stage"; exit 2 ;;
esac
