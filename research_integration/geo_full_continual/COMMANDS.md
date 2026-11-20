# Reproducible commands (repo root; DOCO env interpreter `reproduction_setup/.runtime/mamba/envs/doco/python.exe`)

```
# CPU tests and freeze
CUDA_VISIBLE_DEVICES=-1 python -B -m research_integration.geo_full_continual.test_geo
python -B -m research_integration.geo_full_continual.run_geo --freeze

# preflight
python -B -m research_integration.geo_full_continual.run_geo --selector-check
python -B -m research_integration.geo_full_continual.run_geo --run A0 --domain-index 0 --tag preflight
python -B -m research_integration.geo_full_continual.run_geo --run A0 --domain-index 1 --tag preflight
python -B -m research_integration.geo_full_continual.run_geo --run GEO --domain-index 0 --batches 10 --tag det1
python -B -m research_integration.geo_full_continual.run_geo --run GEO --domain-index 0 --batches 10 --tag det2

# full continual GEO (i = 0..14, sequential; each resumes from i-1)
python -B -m research_integration.geo_full_continual.run_geo --run GEO --domain-index i --tag main

# analysis
CUDA_VISIBLE_DEVICES=-1 python -B -m research_integration.geo_full_continual.summarize_geo --tag main
```

## SHA256 (frozen; FREEZE.json)
- PROTOCOL.md: `b23b8938292dfb3d83cf77065e2065b52ea7a94dcc1e14762c691ac5f42b98d9`
- geo_lib.py: `d17a5447a6d88d3751cf2bc51b84fcf37f8647b445af545b0499fe8b3911558d`
- test_geo.py: `4d69fee62f15fac3fd9c85e7a61615dc9145c09a5c18cee85ddf46c6669c5adf`
- run_geo.py: `3e5471abd98b757575a1566ab90de47b16bf6ece17c6eeb07a5b1f2b97a854fc`
- summarize_geo.py: `d61052c70356d02ce714b9cef9655bc96fb457cb5167b395de415f4988b669ce`
