#!/usr/bin/env bash
# PART 20: host temperature / GPU power every 10 s, synced to disk, to diagnose the unclean reboots of 2026-12-13.
cd "$(dirname "$0")/../PACE_FINAL/20_part20/logs"
for h in /sys/class/hwmon/*; do [ "$(cat $h/name)" = coretemp ] && C=$h; done
while true; do
  echo "$(date '+%F %T'),$(cat $C/temp1_input),$(cut -d' ' -f1 /proc/loadavg),$(nvidia-smi --query-gpu=temperature.gpu,power.draw.instant,utilization.gpu,memory.used --format=csv,noheader,nounits | tr -d ' ')" >> hw_log.csv
  sync -d hw_log.csv; sleep 10
done
