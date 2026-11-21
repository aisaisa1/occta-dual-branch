"""LAION-C (ImageNet-L + OOD-L, intensity level 3) variant of the verified P1 Table-1 pipeline.

Import this module BEFORE any other research_integration module in a LAION process. It rebinds the ImageNet-C constants
of preprocessing_table1.{protocol,runtime,preflight} in memory only; no shared file is modified. The protocol version
string changes, so every LAION artifact carries a protocol hash distinct from the ImageNet-C runs.
"""
import inspect
import textwrap
from pathlib import Path

# Amendment L1 (2026-11-20): the shared preprocessing_table1/runtime.py was overwritten on 2026-11-14 (see
# e0028_compat/__init__.py). Use the SHA-pinned archived runtime that built the ImageNet-C P1 cache, as every SM
# harness does, BEFORE anything imports the shared runtime.
from research_integration.e0028_compat import install_runtime as _install_runtime
_install_runtime()
from research_integration.preprocessing_table1 import protocol as P
from research_integration.preprocessing_table1 import preflight as PF
from research_integration.preprocessing_table1 import runtime as RT

LAION_CORRUPTIONS = ("mosaic", "vertical_lines", "glitched", "luminance", "geometric_shapes", "sticker")
LAION_SEVERITY = 3
LAION_P1_ROOT = Path("E:/DOCO_PREPROCESSING/LAION_P1")
PROTOCOL_VERSION = "doco-table1-laion-p1-v1"


def _rebind(module, name, value):
    if hasattr(module, name):
        setattr(module, name, value)


for _m in (P, PF, RT):
    _rebind(_m, "CORRUPTIONS", LAION_CORRUPTIONS)
    _rebind(_m, "SEVERITY", LAION_SEVERITY)
    _rebind(_m, "PROTOCOL_VERSION", PROTOCOL_VERSION)
P.FROZEN_CONFIG = dict(P.FROZEN_CONFIG, benchmark="laion_c", severity=LAION_SEVERITY, corruptions=list(LAION_CORRUPTIONS))
for _m in (PF, RT):
    _rebind(_m, "FROZEN_CONFIG", P.FROZEN_CONFIG)


def _recompile(module, func_name, replacements):
    src = textwrap.dedent(inspect.getsource(getattr(module, func_name)))
    for old, new in replacements:
        if old not in src:
            raise RuntimeError(f"laion patch: pattern not found in {module.__name__}.{func_name}: {old!r}")
        src = src.replace(old, new)
    exec(compile(src, f"<laion:{module.__name__}.{func_name}>", "exec"), module.__dict__)


# native config: benchmark id (the corruption list and severity are read from the rebound constants)
_recompile(RT, "load_native_config", [('"CORRUPTION.ID_BENCHMARK", "imagenet_c"', '"CORRUPTION.ID_BENCHMARK", "laion_c"')])
# static preflight config and frozen-order check
_recompile(PF, "_load_static_cfg", [('ID_BENCHMARK="imagenet_c"', 'ID_BENCHMARK="laion_c"')])
_recompile(PF, "run_static_preflight", [(
    '''tuple(CORRUPTIONS) == (
            "gaussian_noise", "shot_noise", "impulse_noise", "defocus_blur", "glass_blur",
            "motion_blur", "zoom_blur", "snow", "frost", "fog", "brightness", "contrast",
            "elastic_transform", "pixelate", "jpeg_compression",
        ),
        "15 corruptions in frozen order",''',
    '''tuple(CORRUPTIONS) == ("mosaic", "vertical_lines", "glitched", "luminance", "geometric_shapes", "sticker"),
        "6 LAION-C corruptions in frozen order",''')])
# The base yaml (ood_doco.yaml) is still the ImageNet-C file; LAION values are CLI overrides. Verify the base is intact.
PF._IMAGENET_C_BASE = ("gaussian_noise", "shot_noise", "impulse_noise", "defocus_blur", "glass_blur", "motion_blur", "zoom_blur",
                       "snow", "frost", "fog", "brightness", "contrast", "elastic_transform", "pixelate", "jpeg_compression")
_recompile(PF, "static_config_checks", [('tuple(values["CORRUPTION"]["TYPE"]) == CORRUPTIONS', 'tuple(values["CORRUPTION"]["TYPE"]) == _IMAGENET_C_BASE')])

