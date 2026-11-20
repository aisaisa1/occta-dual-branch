# Copy to env_5080.sh (not committed) and adjust. Source before every run:  source research_integration/port_5080/env_5080.sh
export VRDD_DATA_ROOT="/media/aisya/Data/Dual Branch/data"       # contains ImageNet/, ImageNet-C/, PLACES365-C/, ... (keep the quotes: the path has a space)
export VRDD_P1_ROOT="/media/aisya/Data/DOCO_5080/P1CACHE/P1"     # build_p1 --output-root /media/aisya/Data/DOCO_5080/P1CACHE
export VRDD_WORK_ROOT="/media/aisya/Data/DOCO_5080/work"         # harness runs + DOCO_SM/src_stats_*.pt
# optional: VRDD_POOL, VRDD_SMOKE_DIR (defaults are the copies in research_integration/port_5080/)
export CUBLAS_WORKSPACE_CONFIG=":4096:8"
