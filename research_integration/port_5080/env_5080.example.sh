# Copy to env_5080.sh (not committed) and adjust. Source before every run:  source research_integration/port_5080/env_5080.sh
export VRDD_DATA_ROOT="/media/aisya/Data/Dual Branch/data"       # contains ImageNet/, ImageNet-C/, PLACES365-C/, ... (keep the quotes: the path has a space)
export VRDD_P1_ROOT="/media/aisya/Data/DOCO_5080/P1CACHE/P1"     # build_p1 --output-root /media/aisya/Data/DOCO_5080/P1CACHE
export VRDD_WORK_ROOT="/media/aisya/Data/DOCO_5080/work"         # harness runs + DOCO_SM/src_stats_*.pt
# optional: VRDD_POOL, VRDD_SMOKE_DIR (defaults are the copies in research_integration/port_5080/)
export CUBLAS_WORKSPACE_CONFIG=":4096:8"
# Amendment A3: torch >= 2.6 defaults torch.load(weights_only=True); the archived runtime and run_e0028 load our own
# boundary states (numpy scalars inside) without that argument, as torch 2.0.1 did. Restore the 2.0.1 default.
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
