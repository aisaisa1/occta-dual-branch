"""LAION-C patch for the SM harness process (archived E0028 runtime). Import AFTER geo_full_continual.run_geo installed the
archived runtime and BEFORE the harness module is executed. Rebinds benchmark constants in memory only."""
import inspect
import textwrap

from research_integration.geo_full_continual import run_geo as R  # archived runtime installed here
from research_integration.preprocessing_table1 import protocol as P

LAION_CORRUPTIONS = ("mosaic", "vertical_lines", "glitched", "luminance", "geometric_shapes", "sticker")
LAION_SEVERITY = 3
PROTOCOL_VERSION = "doco-table1-laion-p1-v1"

rt, G = R.rt, R.G
for m in (P, rt):
    for k, v in (("CORRUPTIONS", LAION_CORRUPTIONS), ("SEVERITY", LAION_SEVERITY), ("PROTOCOL_VERSION", PROTOCOL_VERSION)):
        if hasattr(m, k):
            setattr(m, k, v)
P.FROZEN_CONFIG = dict(P.FROZEN_CONFIG, benchmark="laion_c", severity=LAION_SEVERITY, corruptions=list(LAION_CORRUPTIONS))
if hasattr(rt, "FROZEN_CONFIG"):
    rt.FROZEN_CONFIG = P.FROZEN_CONFIG
G.DOMAINS = LAION_CORRUPTIONS

src = textwrap.dedent(inspect.getsource(rt.load_native_config))
old = '"CORRUPTION.ID_BENCHMARK", "imagenet_c"'
if old not in src:
    raise RuntimeError("laion sm_patch: benchmark literal not found in archived load_native_config")
exec(compile(src.replace(old, '"CORRUPTION.ID_BENCHMARK", "laion_c"'), "<laion:rt.load_native_config>", "exec"), rt.__dict__)
