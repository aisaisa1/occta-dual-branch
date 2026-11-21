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
_IMAGENET_C_DOMAINS = tuple(G.DOMAINS)
G.DOMAINS = LAION_CORRUPTIONS

# Amendment L2 (2026-11-20): geo_add.run_add.verify() checks the frozen ImageNet-C reference files (GEO-FC/GEO-T1 outputs,
# P1 refs) whose paths it builds from G.DOMAINS; with the LAION names it raised KeyError. Run the unchanged integrity check
# with the ImageNet-C domain names, then restore the LAION names.
from research_integration.geo_add import run_add as _RA  # noqa: E402
_ra_verify = _RA.verify


def _verify_imagenet_c_refs(full=False):
    cur = G.DOMAINS
    G.DOMAINS = _IMAGENET_C_DOMAINS
    try:
        return _ra_verify(full)
    finally:
        G.DOMAINS = cur


_RA.verify = _verify_imagenet_c_refs

src = textwrap.dedent(inspect.getsource(rt.load_native_config))
old = '"CORRUPTION.ID_BENCHMARK", "imagenet_c"'
if old not in src:
    raise RuntimeError("laion sm_patch: benchmark literal not found in archived load_native_config")
exec(compile(src.replace(old, '"CORRUPTION.ID_BENCHMARK", "laion_c"'), "<laion:rt.load_native_config>", "exec"), rt.__dict__)

# Amendment L3 (2026-11-20): the LAION P1 cache records image paths under its own data root E:\DOCO (run_p1 --data-root),
# while update_e0.translated() / integrity.P1_ROOT accept only the ImageNet-C P1 root D:\datasets\DOCO. Use the LAION P1
# root, keeping the identity mapping that integrity.use_p1_image_root() asserts. Images are read in the main process.
from pathlib import Path as _Path  # noqa: E402
from research_integration.e0028_compat import integrity as _I  # noqa: E402
from research_integration.hguc_e0 import update_e0 as _E0  # noqa: E402

LAION_P1_IMAGE_ROOT = _Path(r"E:\DOCO")
_I.P1_ROOT = LAION_P1_IMAGE_ROOT


def _translated_laion(path):
    original = str(path)
    prefix = str(LAION_P1_IMAGE_ROOT)
    if not original.startswith(prefix):
        raise RuntimeError(f"cached path has unexpected root: {original}")
    return _E0.DATA / original[len(prefix):].lstrip("\/").replace("\\", "/")


_E0.translated = _translated_laion
