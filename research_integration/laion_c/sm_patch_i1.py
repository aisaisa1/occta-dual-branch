"""LAION-C intensity 1 patch for the SM harness process (SM15 stage 2, amendment A15-L1). Use instead of laion_c.sm_patch:
imports the unchanged laion_c.sm_patch (archived runtime, LAION constants, G.DOMAINS, amendments L1-L3) and then rebinds only
SEVERITY 3 -> 1 and the protocol version string, in memory. No existing file is modified."""
from research_integration.laion_c import sm_patch as _SP  # noqa: F401  (intensity-3 harness patch first, unchanged)
from research_integration.preprocessing_table1 import protocol as P

LAION_CORRUPTIONS = _SP.LAION_CORRUPTIONS
LAION_SEVERITY = 1
PROTOCOL_VERSION = "doco-table1-laion-p1-v1-i1"

rt = _SP.rt
for _m in (P, rt):
    if hasattr(_m, "SEVERITY"):
        _m.SEVERITY = LAION_SEVERITY
    if hasattr(_m, "PROTOCOL_VERSION"):
        _m.PROTOCOL_VERSION = PROTOCOL_VERSION
P.FROZEN_CONFIG = dict(P.FROZEN_CONFIG, severity=LAION_SEVERITY)
if hasattr(rt, "FROZEN_CONFIG"):
    rt.FROZEN_CONFIG = P.FROZEN_CONFIG
