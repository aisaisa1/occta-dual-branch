#!/bin/bash
# GEO-ADD autonomous pipeline: preflight -> Stage 1 (Places: ADD, ADD_RAND, DROP) -> frozen decision -> Stage 2 (ADD x 5 streams) iff gate.
cd "/c/Users/s2/cl try/DOCO"
PY=reproduction_setup/.runtime/mamba/envs/doco/python.exe
M="-B -m research_integration.geo_add.run_add"
L=research_integration/geo_add/logs/pipeline.txt
D=research_integration/geo_add/logs
step(){ echo "$(date +%H:%M:%S) START $1" >> $L; shift; "$@" > $D/$LOGN.log 2>&1; rc=$?; echo "$(date +%H:%M:%S) EXIT $LOGN $rc" >> $L; return $rc; }
die(){ echo "$(date +%H:%M:%S) $1" >> $L; echo DONE >> $L; exit 1; }
LOGN=pf_equiv;  step equiv  $PY $M --run GEO --stream places365 --domain-index 0 --batches 10 --tag equiv || die "PREFLIGHT_FAILED equiv"
LOGN=pf_a0_d0;  step a0d0   $PY $M --run A0 --stream places365 --domain-index 0 --tag preflight || die "PREFLIGHT_FAILED a0_d0"
LOGN=pf_a0_d1;  step a0d1   $PY $M --run A0 --stream places365 --domain-index 1 --batches 10 --tag preflight || die "PREFLIGHT_FAILED a0_d1"
LOGN=pf_det1;   step det1   $PY $M --run ADD_RAND --stream places365 --domain-index 0 --batches 10 --tag det1 || die "PREFLIGHT_FAILED det1"
LOGN=pf_det2;   step det2   $PY $M --run ADD_RAND --stream places365 --domain-index 0 --batches 10 --tag det2 || die "PREFLIGHT_FAILED det2"
LOGN=pf_add;    step smokeA $PY $M --run ADD --stream places365 --domain-index 0 --batches 10 --tag smoke || die "PREFLIGHT_FAILED smoke ADD"
LOGN=pf_drop;   step smokeD $PY $M --run DROP --stream places365 --domain-index 0 --batches 10 --tag smoke || die "PREFLIGHT_FAILED smoke DROP"
LOGN=pf_check;  step check  env CUDA_VISIBLE_DEVICES=-1 $PY -B -m research_integration.geo_add.preflight_check || die "PREFLIGHT_FAILED check"
echo "$(date +%H:%M:%S) PREFLIGHT_PASS" >> $L
for arm in ADD ADD_RAND DROP; do for i in $(seq 0 14); do
  LOGN=s1_${arm}_$(printf %02d $i); step "s1 $arm $i" $PY $M --run $arm --stream places365 --domain-index $i --tag main || die "STAGE1_FAILED $arm $i"
done; done
LOGN=s1_summary; step s1sum env CUDA_VISIBLE_DEVICES=-1 $PY -B -m research_integration.geo_add.summarize_add --stage 1 || die "STAGE1_SUMMARY_FAILED"
GATE=$($PY -c "import json;print(json.load(open('research_integration/geo_add/results/STAGE1_DECISION.json'))['stage2_gate'])")
echo "$(date +%H:%M:%S) STAGE1_GATE $GATE" >> $L
if [ "$GATE" != "True" ]; then echo DONE >> $L; exit 0; fi
for s in textures inaturalist sun ssb_hard ninco; do for i in $(seq 0 14); do
  LOGN=s2_${s}_$(printf %02d $i); step "s2 $s $i" $PY $M --run ADD --stream $s --domain-index $i --tag main || die "STAGE2_FAILED $s $i"
done; done
LOGN=s2_summary; step s2sum env CUDA_VISIBLE_DEVICES=-1 $PY -B -m research_integration.geo_add.summarize_add --stage 2 || die "STAGE2_SUMMARY_FAILED"
LOGN=verify_full; step vf env CUDA_VISIBLE_DEVICES=-1 $PY $M --verify-full || die "VERIFY_FULL_FAILED"
echo DONE >> $L
