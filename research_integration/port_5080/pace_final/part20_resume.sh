#!/usr/bin/env bash
# PART 20: one command after a reboot. Mounts the data disk read-only if it is missing (udisks, no root), then starts the
# CPU and GPU chains that are not already running. Finished stages / streams / domains are skipped by the chains.
set -uo pipefail
cd "$(dirname "$0")/../../.."
D=/media/aisya/Data
mountpoint -q $D || udisksctl mount -b /dev/disk/by-uuid/E22E62F92E62C5DF -t ntfs -o ro --no-user-interaction
[ -d "$D/Dual Branch/data/ImageNet-C" ] || { echo "data disk not available, nothing started"; exit 1; }
P=research_integration/port_5080/pace_final; R=research_integration/port_5080/PACE_FINAL
mkdir -p $R/20_part20/logs $R/21_baselines_p1/logs
pgrep -f '^bash .*part20_cpu_chain.sh' > /dev/null || { echo "$(date '+%F %T') RESUME" >> $R/20_part20/logs/cpu_chain.txt; setsid nohup bash $P/part20_cpu_chain.sh > /dev/null 2>&1 < /dev/null & }
pgrep -f '^bash .*part20_gpu_chain.sh' > /dev/null || { echo "$(date '+%F %T') RESUME" >> $R/21_baselines_p1/logs/gpu_chain.txt; setsid nohup bash $P/part20_gpu_chain.sh >> $R/21_baselines_p1/logs/gpu_chain.nohup 2>&1 < /dev/null & }
pgrep -f '^bash .*part20_hw_log.sh' > /dev/null || { setsid nohup bash $P/part20_hw_log.sh > /dev/null 2>&1 < /dev/null & }
sleep 2; pgrep -fa '^bash .*part20_(cpu|gpu|hw)_(chain|log).sh'
