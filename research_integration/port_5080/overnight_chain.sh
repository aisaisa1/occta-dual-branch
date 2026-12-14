#!/usr/bin/env bash
# Overnight GPU chain 2026-12-08 (researcher's unattended queue). One GPU job at a time. Each stage runs in its own
# `set -euo pipefail` subshell; a failing stage is logged (and noted in TIER2_REPORT by the summary step) and the chain
# continues with the next stage that does not depend on it. Commit + push after every stage (push failure tolerated).
#   nohup bash research_integration/port_5080/overnight_chain.sh > research_integration/port_5080/PACE_FINAL/overnight_20261208.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/../.."
source research_integration/port_5080/online/env_p11.sh
P=research_integration/port_5080
EXP=$VRDD_5080_ROOT/PACE_FINAL_EXPERIMENTS
export K2P_ROOT=$VRDD_5080_ROOT/K2_PLUGIN
STATUS=$P/PACE_FINAL/overnight_status.tsv
log() { echo "$(date '+%F %T') $*"; }
mark() { printf '%s\t%s\t%s\t%s\n' "$(date '+%F %T')" "$1" "$2" "$3" >> "$STATUS"; log "STAGE $1 -> $2 ($3)"; }
gpu_idle() { while nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q .; do sleep 60; done; }
commit() {  # commit <message> <paths...>
  local msg=$1; shift
  git add -- "$@" 2>/dev/null || true
  if ! git diff --cached --quiet; then
    git commit -q -m "$msg" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" && log "commit $(git log --oneline -1)"
  fi
  git push -q origin setup-5080 2>&1 | tail -1 || log "push failed (will retry next stage)"
}
# temperature / VRAM monitor (every 10 min, into the same log)
( while true; do log "GPU $(nvidia-smi --query-gpu=temperature.gpu,memory.used,utilization.gpu,power.draw --format=csv,noheader)"; sleep 600; done ) &
MON=$!
trap 'kill $MON 2>/dev/null' EXIT

# ---------- stage 0: wait for the SM12 screen already running (PART 12, A12) ----------
log "wait for SM12 (logs/sm12_chain.txt)"
until grep -qE "SM12 COMPLETE|FAILED|BLOCKED" $P/logs/sm12_chain.txt; do sleep 120; done
(
  set -euo pipefail
  mkdir -p $P/sm12/runs
  for arm in PO_LR_MLL3 PO_LR_MLL2; do
    for d in "$VRDD_WORK_ROOT"/DOCO_SM/runs/main/places365/$arm/*/; do
      [ -d "$d" ] || continue
      o=$P/sm12/runs/$arm/$(basename "$d"); mkdir -p "$o"
      for f in metrics.json COMPLETE.json batches.csv run_state.json; do [ -f "$d/$f" ] && cp "$d/$f" "$o/"; done
    done
  done
)
if grep -q "SM12 COMPLETE" $P/logs/sm12_chain.txt; then mark PART12_SM12 DONE "see strong_method/SM12_REPORT.json"; else mark PART12_SM12 FAILED "see logs/sm12_chain.txt"; fi
commit "PART 12 SM12 screen (A12): MLL3/MLL2 Places365 seed 1 runs, chain log and report" \
  research_integration/strong_method/SM12_REPORT.json $P/logs/sm12_chain.txt $P/logs/sm12_screen.out $P/sm12/runs $STATUS

# ---------- stage 1: PART 11 B (Fig 2(b)); C skipped because A (ON-R) failed (§E) ----------
gpu_idle
(
  set -euo pipefail
  for f in "$EXP"/14_ratio_full/dino/lists/r0*_missing.npz; do
    b=$(basename "$f" _missing.npz); rk=${b%%_*}; st=${b#*_}
    DB0_OUT=$EXP/14_ratio_full/dino python -B -m research_integration.port_5080.dino_list_infer --list "$f" --name "$rk/$st"
  done
  python -B -m research_integration.port_5080.pace_final.p11_ratio_full eval \
    --label "replay; PART 11 A ON-R FAIL (literal), replay within 0.01 H per closure amendment"
) && mark PART11_B DONE "PACE_FINAL/14_ratio_full/RATIO.md" || mark PART11_B FAILED "see log"
mark PART11_C SKIPPED "A (ON-R) failed: C not run per §E"
commit "PART 11 B (A11): Fig 2(b) K2 effect vs unknown ratio, ViT-only and full PACE, seed 1 exploratory (C skipped: ON-R failed)" \
  $P/PACE_FINAL/14_ratio_full $STATUS

# ---------- stage 2: PART 10 K2 plug-in (A10) ----------
mark PART10_stamp BLOCKED "G-lin from code: output = mean of softmax over views (imagenet/method/stamp.py:186-217); no GPU run"
gpu_idle
P10_OK=1
(
  set -euo pipefail
  python -B $P/k2_plugin/launch.py --bench imagenet_c --methods ostta --datasets places365 --types gaussian_noise --root gate_native --entry native
  python -B $P/k2_plugin/launch.py --bench imagenet_c --methods ostta --datasets places365 --types gaussian_noise --root gate_wrapped --entry wrapped
  python -B $P/k2_plugin/gate_wrapper.py imagenet_c ostta places365
) && mark PART10_wrapper_gate PASS "PACE_FINAL/10_k2_plugin/wrapper_gate.json" || { mark PART10_wrapper_gate BLOCKED "wrapper gate failed"; P10_OK=0; }
commit "PART 10 (A10): wrapper gate (native vs wrapped, ostta places365 domain 0)" $P/PACE_FINAL/10_k2_plugin $STATUS
if [ $P10_OK = 1 ]; then
  ( set -euo pipefail; python -B $P/k2_plugin/source_moments.py ) && mark PART10_source_moments DONE "source_moments_report.md" \
    || mark PART10_source_moments FAILED "see log"
  commit "PART 10 (A10): A0-matched source moments (300 ImageNet train images)" $P/PACE_FINAL/10_k2_plugin $STATUS
  T0=$(date +%s)
  for bench in imagenet_c laion_c; do
    for m in ostta eataunient doco; do
      gpu_idle
      ( set -euo pipefail; python -B $P/k2_plugin/launch.py --bench $bench --methods $m --seed 1 --root runs ) \
        && mark "PART10_${bench}_${m}_s1" DONE "$K2P_ROOT/runs/$bench/$m/s1" || mark "PART10_${bench}_${m}_s1" BLOCKED "see launch STATUS in log"
      commit "PART 10 (A10): native $m $bench seed 1 runs (logits outside repo)" $STATUS
    done
  done
  H=$(( ($(date +%s) - T0) / 3600 ))
  log "PART 10 B1+B2 GPU hours ~ $H"
  if [ "$H" -le 24 ]; then
    for sd in 2 3; do for m in ostta eataunient doco; do
      gpu_idle
      ( set -euo pipefail; python -B $P/k2_plugin/launch.py --bench imagenet_c --methods $m --seed $sd --root runs ) \
        && mark "PART10_imagenet_c_${m}_s${sd}" DONE "B3" || mark "PART10_imagenet_c_${m}_s${sd}" BLOCKED "see log"
      commit "PART 10 (A10): B3 native $m imagenet_c seed $sd" $STATUS
    done; done
  else
    mark PART10_B3 SKIPPED "B1+B2 took $H GPU h > 24"
  fi
fi
log "OVERNIGHT CHAIN DONE"
