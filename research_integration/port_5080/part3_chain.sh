#!/usr/bin/env bash
# Part 3 on the 5080 (PART3_5080_PROMPT.md): closed-set IN-A, IN-R, IN-Sketch, IN-L for Table 3. One GPU job at a time; waits
# while the GPU is busy; never kills other processes; resume-safe; stops at the first failed gate. Run from the repo root.
#   bash research_integration/port_5080/part3_chain.sh lists     # CPU: Tahap 1 (build + Gate 1)
#   nohup bash research_integration/port_5080/part3_chain.sh gpu > research_integration/port_5080/logs/part3_gpu.out 2>&1 &
#   bash research_integration/port_5080/part3_chain.sh tables    # CPU: Tahap 3
set -euo pipefail
stage=$1
: "${VRDD_5080_ROOT:?source research_integration/port_5080/env_5080.sh first}"; : "${VRDD_DATA_ROOT:?}"
BASE="$VRDD_5080_ROOT/work_closed_p3"
case "$BASE" in /mnt/data_recovery*) echo "Part 3 root on the read-only SSD: refuse"; exit 1;; esac
mkdir -p "$BASE" && touch "$BASE/.rw" && rm "$BASE/.rw" || { echo "Part 3 root not writable"; exit 1; }
L=research_integration/port_5080/logs; mkdir -p "$L"; T=$L/part3_chain.txt
DSETS="imagenet_a imagenet_r imagenet_sketch imagenet_l"
say() { echo "$(date '+%F %T') $*" | tee -a "$T"; }
ndom() { [ "$1" = imagenet_l ] && echo 6 || echo 1; }
nbat() { [ "$1" = imagenet_l ] && echo 78 || echo 79; }
nsam() { [ "$1" = imagenet_l ] && echo 4992 || echo 5000; }
manifest_complete() { python -c "import json,sys; m=json.load(open('$1')); sys.exit(0 if (m.get('result') or {}).get('status') in ('COMPLETE','SKIPPED_COMPLETE') else 1)" 2>/dev/null; }
# harness run of one arm over the dataset's domains; a domain counts only if COMPLETE.json says complete with all native batches
harness() {  # ds arm seed tag [first last]
  local ds=$1 arm=$2 seed=$3 tag=$4 first=${5:-0} last=${6:-$(( $(ndom "$1") - 1 ))}
  export VRDD_P1_ROOT="$BASE/P1CLOSED_$ds/P1" VRDD_WORK_ROOT="$BASE/$ds"
  local runs="$VRDD_WORK_ROOT/DOCO_SM/runs"
  for i in $(seq "$first" "$last"); do
    local d; d=$(ls -d "$runs/$tag/places365/$arm/$(printf %02d "$i")"_* 2>/dev/null | head -1 || true)
    if [ -n "$d" ] && [ -f "$d/COMPLETE.json" ] && python -c "import json,sys; sys.exit(0 if json.load(open('$d/COMPLETE.json')).get('complete') else 1)"; then continue; fi
    [ -n "$d" ] && block "$ds" "$tag" "$arm" "$i"  # leftover partial / interrupted directory: keep it, out of the way
    local lg="$L/p3_${ds}_${tag}_${arm}_s${seed}_$(printf %02d "$i").log"
    say "START $ds $arm s$seed $tag $i"
    python -B -m research_integration.port_5080.run_sm_closed_p3 --dataset "$ds" --run "$arm" --seed "$seed" --tag "$tag" \
      --domain-index "$i" > "$lg" 2>&1 || { say "FAILED $ds $arm s$seed $tag $i"; tail -5 "$lg" | tee -a "$T"; block "$ds" "$tag" "$arm" "$i"; return 1; }
    d=$(ls -d "$runs/$tag/places365/$arm/$(printf %02d "$i")"_* | head -1)
    if ! python - "$d" "$(nbat "$ds")" <<'EOF'
import json, sys
d, nb = sys.argv[1], int(sys.argv[2])
c = json.load(open(f"{d}/COMPLETE.json")); s = json.load(open(f"{d}/run_state.json"))
ok = bool(c.get("complete")) and s.get("status") == "COMPLETE" and int(s["gates"]["batches"]) == nb
print(json.dumps({"dir": d, "complete": c.get("complete"), "status": s.get("status"), "batches_run": s["gates"]["batches"],
                  "native_batches": nb}))
sys.exit(0 if ok else 1)
EOF
    then say "INCOMPLETE $ds $arm s$seed $tag $i: harness did not run all $(nbat "$ds") native batches"; block "$ds" "$tag" "$arm" "$i"; return 1; fi
    tail -1 "$lg" | tee -a "$T"
  done
}
block() {  # move a failed / incomplete run directory to runs/_blocked_rw (never delete)
  local runs="$BASE/$1/DOCO_SM/runs" d
  d=$(ls -d "$runs/$2/places365/$3/$(printf %02d "$4")"_* 2>/dev/null | head -1 || true)
  [ -n "$d" ] || return 0
  mkdir -p "$runs/_blocked_rw"; mv "$d" "$runs/_blocked_rw/$2_$3_$(basename "$d")_$(date +%Y%m%d%H%M%S)"
  say "moved $d -> $runs/_blocked_rw/"
}
case "$stage" in
  lists)
    python -B -m research_integration.port_5080.closed_lists_p3 build --data-dir "$VRDD_DATA_ROOT" > "$L/part3_lists.txt"
    python -B -m research_integration.port_5080.closed_lists_p3 verify --data-dir "$VRDD_DATA_ROOT" > "$L/part3_gate1.txt" \
      && say "GATE1 PASS" || { say "GATE1 FAIL"; exit 1; } ;;
  gpu)
    while nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q .; do echo "$(date +%T) GPU busy, waiting" >> "$T"; sleep 300; done
    python -c "import json,sys; sys.exit(0 if json.load(open('$L/part3_gate1.json'))['gate1_pass'] else 1)" || { say "Gate 1 not passed: stop"; exit 1; }
    say "GPU start"
    # ---- 2.1 closed P1 caches (= DOCO+P1 seed 1); Gate 2: IN-A smoke + counts
    SM="$BASE/P1SMOKE_imagenet_a"
    if ! manifest_complete "$SM/P1_5080_MANIFEST_places365.json"; then
      say "BUILD P1 smoke imagenet_a (1 domain)"
      python -B -m research_integration.port_5080.build_p1_closed_p3 --dataset imagenet_a --output-root "$SM" --resume --smoke-domains 1 \
        > "$L/p3_build_p1_smoke_imagenet_a.log" 2>&1 || { say "GATE2 FAIL: smoke build"; tail -5 "$L/p3_build_p1_smoke_imagenet_a.log" | tee -a "$T"; exit 1; }
    fi
    for ds in $DSETS; do
      out="$BASE/P1CLOSED_$ds"
      if ! manifest_complete "$out/P1_5080_MANIFEST_places365.json"; then
        say "BUILD P1 $ds"
        python -B -m research_integration.port_5080.build_p1_closed_p3 --dataset "$ds" --output-root "$out" --resume \
          > "$L/p3_build_p1_${ds}.log" 2>&1 || { say "FAILED build P1 $ds"; tail -5 "$L/p3_build_p1_${ds}.log" | tee -a "$T"; exit 1; }
      fi
      python - "$out/P1/places365" "$(nsam "$ds")" "$(nbat "$ds")" "$(ndom "$ds")" "$ds" "$SM/P1/places365" <<'EOF' | tee -a "$T" || { say "GATE2 FAIL $ds"; exit 1; }
import json, sys
from pathlib import Path
root, n, nb, nd, ds, smoke = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5], Path(sys.argv[6])
doms = sorted((root / "domains").iterdir())
bad = [] if len(doms) == nd else [f"{len(doms)} domains != {nd}"]
for d in doms:
    m = json.load(open(d / "metrics.json"))
    if (m["known_total"], m["unknown_total"], m["batches"], m["n_samples"]) != (n, 0, nb, n):
        bad.append(f"{d.name}: known {m['known_total']} unknown {m['unknown_total']} batches {m['batches']}")
res = {"dataset": ds, "domains": len(doms), "acc": [round(100 * json.load(open(d / "metrics.json"))["acc"], 2) for d in doms]}
if ds == "imagenet_a":
    a = json.load(open(doms[0] / "metrics.json"))["logits_sha256"]
    b = json.load(open(sorted((smoke / "domains").iterdir())[0] / "metrics.json"))["logits_sha256"]
    res["smoke_logits_sha256_equal"] = a == b
    if a != b:
        bad.append("smoke logits sha256 differ")
res["gate2"] = "PASS" if not bad else f"FAIL {bad}"
print("GATE2", json.dumps(res))
sys.exit(0 if not bad else 1)
EOF
    done
    say "P1 caches COMPLETE (Gate 2 PASS)"
    # ---- 2.2 Source (inference only)
    for ds in $DSETS; do
      so="$BASE/P1CLOSED_SOURCE_$ds"
      if [ ! -f "$so/SOURCE_MANIFEST.json" ]; then
        [ -e "$so" ] && { mkdir -p "$BASE/_blocked_rw"; mv "$so" "$BASE/_blocked_rw/$(basename "$so")_$(date +%Y%m%d%H%M%S)"; }
        python -B -m research_integration.port_5080.closed_source_p3 --dataset "$ds" --output-root "$so" > "$L/p3_source_${ds}.log" 2>&1 \
          || { say "FAILED source $ds"; tail -5 "$L/p3_source_${ds}.log" | tee -a "$T"; exit 1; }
      fi
      say "SOURCE $ds $(python -c "import json; m=json.load(open('$so/SOURCE_MANIFEST.json')); print(round(100*m['mean_acc'],2))")"
    done
    # ---- 2.3 Gate 3: harness A0 seed 1, domain 0 of every dataset, bitwise vs the cache on every native batch (incl. the last 8)
    for ds in $DSETS; do
      harness "$ds" A0 1 main 0 0 || { say "GATE3 FAIL $ds: stop (amendment required before the next run)"; exit 1; }
      say "GATE3 PASS $ds"
    done
    # ---- 2.4 adaptation arms
    for ds in $DSETS; do
      harness "$ds" PO_LR 1 main || { say "FAILED $ds PO_LR s1: stop"; exit 1; }
      for sd in 2 3; do for arm in A0 PO_LR; do
        harness "$ds" "$arm" "$sd" "seed$sd" || { say "FAILED $ds $arm s$sd: stop"; exit 1; }; done; done
      say "ARMS COMPLETE $ds"
    done
    # ---- 2.5 frozen DINOv2-L lc (local hub cache only)
    for ds in $DSETS; do
      python -B -m research_integration.port_5080.dino_list_infer --list "research_integration/port_5080/p1_samples/closed_${ds}.npz" \
        --name "closed_p3/$ds" 2>&1 | tee -a "$T" || { say "FAILED dino $ds"; exit 1; }
    done
    say "GPU COMPLETE" ;;
  tables)
    PYTHONIOENCODING=utf-8 python -B -m research_integration.port_5080.tables_part3 > research_integration/port_5080/TABLES_PART3_5080.md
    tail -40 research_integration/port_5080/TABLES_PART3_5080.md ;;
  *) echo "unknown stage $stage"; exit 2 ;;
esac
