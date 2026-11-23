#!/usr/bin/env bash
# PROTOCOL_ST1 chains on the 5080 (one GPU job at a time; waits while the GPU is busy; never kills other processes).
#   nohup bash research_integration/shared_trunk/st_chain.sh stage0 > research_integration/shared_trunk/logs/stage0.out 2>&1 &
#   stage0 : G0a/G0b-mem/G0c checks, DINO source stats, B1 domain 0 at k 18 and 21 (lr 0.1) -> timing projection
#   tune   : the 12 (or 18 if k=12 admitted) tuning runs on the 5-domain sub-stream, then st_analyze tune
#   screen : the main runs listed in ST1_SELECTION.json (Places365 15 domains, seed 1), then st_analyze screen
# Each stage needs its own explicit GPU authorisation from the user.
set -euo pipefail
stage=$1
: "${VRDD_WORK_ROOT:?source research_integration/port_5080/env_5080.sh first}"
export ST_ROOT="${ST_ROOT:-$VRDD_WORK_ROOT/DOCO_ST}"
L=research_integration/shared_trunk/logs; mkdir -p "$L" "$ST_ROOT"; T=$L/st_chain.txt
while nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q .; do echo "$(date +%T) GPU busy, waiting" >> "$T"; sleep 300; done
run() {  # run_st with logging; stops the chain on failure
  echo "$(date +%T) START $*" | tee -a "$T"
  python -B -m research_integration.shared_trunk.run_st "$@" < /dev/null > "$L/run_$(echo "$*" | tr ' ' '_' | tr -d '-').log" 2>&1 \
    || { echo "$(date +%T) FAILED $*" | tee -a "$T"; tail -5 "$L/run_$(echo "$*" | tr ' ' '_' | tr -d '-').log" | tee -a "$T"; exit 1; }
  grep '^ST ' "$L/run_$(echo "$*" | tr ' ' '_' | tr -d '-').log" | tail -3 | tee -a "$T"
}
case "$stage" in
  stage0)
    python -B -m research_integration.shared_trunk.st_stage0 | tee -a "$T"
    [ -f "$ST_ROOT/src_stats_dino_l14.pt" ] || python -B -m research_integration.shared_trunk.st_source_stats | tee -a "$T"
    for k in 18 21; do run --arm B1 --k "$k" --lr 0.1 --tag stage0 --domains 0; done
    python - <<'EOF' | tee -a "$T"
import json, os, glob
r = os.environ["ST_ROOT"]
c = json.load(open(f"{r}/STAGE0_CHECKS.json"))
t = {}
for k in (18, 21):
    m = json.load(open(glob.glob(f"{r}/runs/stage0/places365/B1_k{k}_lr0.1_s1/00_*/metrics.json")[0]))
    t[k] = {"runtime_s": m["runtime_s"], "peak_gib": m["peak_reserved_gib"], "acc": m["pred"]["acc"], "auc_energy": m["pred"]["auc_energy"]}
ks = [18, 21] + ([12] if c["k12_admitted"] else [])
per = {k: t.get(k, t[18])["runtime_s"] * (1 if k != 12 else 2.0) for k in ks}   # k=12 ~ 2x the k=18 top cost (upper)
proj_h = sum(per[k] * 5 * 3 * 2 for k in ks) / 3600   # 5 domains x 3 lr x 2 populations
out = {"timing": t, "k12_admitted": c["k12_admitted"], "tuning_projection_gpu_h": proj_h, "budget_h": 20,
       "drop_rule": "if > 20 h: drop lr 0.01 first, then k = 21"}
json.dump(out, open(f"{r}/STAGE0_TIMING.json", "w"), indent=1); print("STAGE0_TIMING", json.dumps(out))
EOF
    echo "$(date +%T) STAGE0 COMPLETE" | tee -a "$T" ;;
  tune)
    ks="18 21"; lrs="0.01 0.03 0.1"
    python -c "import json,os,sys; c=json.load(open(os.environ['ST_ROOT']+'/STAGE0_CHECKS.json')); sys.exit(0 if c['k12_admitted'] else 1)" && ks="12 18 21"
    [ -n "${ST_DROP_LR001:-}" ] && lrs="0.03 0.1"   # budget rule (set only if STAGE0_TIMING projects > 20 h)
    [ -n "${ST_DROP_K21:-}" ] && ks="${ks/ 21/}"
    for k in $ks; do for lr in $lrs; do for arm in B1 B2; do
      run --arm "$arm" --k "$k" --lr "$lr" --tag tune --domains 0,3,6,9,12
    done; done; done
    python -B -m research_integration.shared_trunk.st_analyze tune | tee -a "$T"
    cp "$ST_ROOT/ST1_SELECTION.json" research_integration/shared_trunk/ST1_SELECTION.json
    echo "$(date +%T) TUNE COMPLETE" | tee -a "$T" ;;
  screen)
    python -c "import json,os; [print(r) for r in json.load(open(os.environ['ST_ROOT']+'/ST1_SELECTION.json'))['main_runs']]" > "$L/main_runs.txt"
    while read -r line; do
      # shellcheck disable=SC2086
      run --arm $line --tag main
    done < "$L/main_runs.txt"
    python -B -m research_integration.shared_trunk.st_analyze screen | tee -a "$T"
    cp "$ST_ROOT/ST1_SCREEN.json" research_integration/shared_trunk/ST1_SCREEN.json
    echo "$(date +%T) SCREEN COMPLETE" | tee -a "$T" ;;
  *) echo "unknown stage $stage"; exit 2 ;;
esac
