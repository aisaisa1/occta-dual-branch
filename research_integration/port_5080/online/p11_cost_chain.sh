#!/usr/bin/env bash
# PART 11 A3/A4: online cost of 4 configs, mode ON-N, Textures domain 01 from the stored domain-00 boundary of its trajectory.
# 3 repeats, configs rotated by the first 3 rows of a 4x4 Latin square; fresh process per run; GPU must be idle before each.
# Domain-00 boundary dirs are symlinks (nothing copied): PO_LR -> main/textures/PO_LR/00_gaussian_noise;
# A0 seed 1 -> P1 cache textures/domains/00_gaussian_noise (+ a COMPLETE.json marker; the harness A0 parity gate then checks
# every batch of domain 01 bitwise against the P1 cache, and the domain-01 boundary against P1).
set -euo pipefail
cd "$(dirname "$0")/../../.."
source research_integration/port_5080/online/env_p11.sh
R=$VRDD_WORK_ROOT/DOCO_SM/runs
declare -A ARM=([A0]=A0 [VIT_K2]=PO_LR [A0_DINO]=A0 [PACE]=PO_LR)
ROWS=("A0 VIT_K2 A0_DINO PACE" "VIT_K2 A0_DINO PACE A0" "A0_DINO PACE A0 VIT_K2")
for rep in 1 2 3; do
  for cfg in ${ROWS[$((rep-1))]}; do
    tag=p11_cost_r${rep}_${cfg}; arm=${ARM[$cfg]}
    d=$R/$tag/textures/$arm/00_gaussian_noise
    if [ ! -e "$d" ]; then
      mkdir -p "$d"
      if [ "$arm" = PO_LR ]; then
        for f in COMPLETE.json boundary_state.pt po_state.pt; do ln -s "$R/main/textures/PO_LR/00_gaussian_noise/$f" "$d/$f"; done
      else
        ln -s "$VRDD_P1_ROOT/textures/domains/00_gaussian_noise/boundary_state.pt" "$d/boundary_state.pt"
        echo '{"complete": true, "note": "PART 11 A3 marker: boundary_state.pt is a symlink to the P1 cache domain 00 (A0 seed 1)"}' > "$d/COMPLETE.json"
      fi
    fi
    n=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)
    if [ "$n" -ne 0 ]; then echo "GPU busy before $tag"; exit 2; fi
    echo "RUN rep=$rep cfg=$cfg $(date +%T)"
    python -B -m research_integration.port_5080.online.pace_online --tag "$tag" --cost "$cfg" 2>&1 | grep -E "^(COST|ARM|BLOCKED)|Error" || true
    ls "$R/$tag/textures/$arm/01_shot_noise/cost.json" >/dev/null 2>&1 || { echo "cost run $tag failed"; exit 1; }
  done
done
echo COST_DONE
