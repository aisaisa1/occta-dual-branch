#!/usr/bin/env bash
# PART 11 A1-A2: online PACE (ON-R + ON-N in one pass), Textures seed 1, 15 domains, tag p11_online. One GPU job at a time.
set -euo pipefail
cd "$(dirname "$0")/../../.."
source research_integration/port_5080/online/env_p11.sh
for i in $(seq 0 14); do
  n=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)
  if [ "$n" -ne 0 ]; then echo "GPU busy before domain $i"; exit 2; fi
  python -B -m research_integration.port_5080.online.pace_online --tag p11_online --domain-index "$i" 2>&1 | grep -E "^(ONLINE|ARM|BLOCKED)|Error|error" || true
  f=$VRDD_WORK_ROOT/DOCO_SM/runs/p11_online/textures/PO_LR/$(printf %02d "$i")_*/online_info.json
  ls $f >/dev/null 2>&1 || { echo "domain $i failed"; exit 1; }
done
echo CHAIN_DONE
