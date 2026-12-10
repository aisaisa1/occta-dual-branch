#!/usr/bin/env bash
# PART 18 (A18) GPU queue after the smokes: section 3 efficiency (idle GPU, 3 repeats, both benches), commit + push;
# then section 2 full accuracy runs B1 -> B2 (acc18.sh commits + pushes per (bench, method)).
set -uo pipefail
cd "$(dirname "$0")/../../.."
source research_integration/port_5080/online/env_p11.sh
export K2P_ROOT=$VRDD_5080_ROOT/BASELINES_18
OUT=research_integration/port_5080/BASELINES_18
echo "$(date '+%F %T') EFF18 START" >> $OUT/chain18.log
python -B research_integration/port_5080/baselines18/eff_launch.py --reps 3 >> $OUT/eff18.log 2>&1
echo "$(date '+%F %T') EFF18 END rc=$?" >> $OUT/chain18.log
git add -f $OUT/efficiency_runs.csv $OUT/eff18.log $OUT/chain18.log
git commit -qm "PART 18 (A18): efficiency runs (section 3, idle GPU, 3 repeats, IN-C + LAION)

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" && git push -q origin setup-5080
bash research_integration/port_5080/baselines18/acc18.sh
echo "$(date '+%F %T') CHAIN18 DONE" >> $OUT/chain18.log
git add -f $OUT/chain18.log $OUT/acc18.log && git commit -qm "PART 18 (A18): chain log

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" && git push -q origin setup-5080
