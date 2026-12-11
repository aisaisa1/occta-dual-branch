"""LAION-C intensity 1 (SM15 stage 2, amendment A15-L1): the LAION-C patch with the intensity level switched in memory.

Import this module BEFORE any other research_integration module in a LAION intensity-1 process (instead of laion_c.patch).
It imports the unchanged laion_c.patch (archived runtime, 6 LAION corruptions, ID_BENCHMARK laion_c, protocol constants) and
then rebinds only SEVERITY 3 -> 1 and the protocol version string, in memory. No existing file is modified; every other
setting (checkpoint, P1 preprocessing, transported source statistics, DOCO hyper-parameters, batch 64, drop_last) is the
intensity-3 setting of PROTOCOL_LAION.
"""
from research_integration.laion_c import patch as _LP  # noqa: F401  (intensity-3 patch first, unchanged)
from research_integration.preprocessing_table1 import protocol as P
from research_integration.preprocessing_table1 import preflight as PF
from research_integration.preprocessing_table1 import runtime as RT

LAION_CORRUPTIONS = _LP.LAION_CORRUPTIONS
LAION_SEVERITY = 1
PROTOCOL_VERSION = "doco-table1-laion-p1-v1-i1"

for _m in (P, PF, RT):
    if hasattr(_m, "SEVERITY"):
        _m.SEVERITY = LAION_SEVERITY
    if hasattr(_m, "PROTOCOL_VERSION"):
        _m.PROTOCOL_VERSION = PROTOCOL_VERSION
P.FROZEN_CONFIG = dict(P.FROZEN_CONFIG, severity=LAION_SEVERITY)
for _m in (PF, RT):
    if hasattr(_m, "FROZEN_CONFIG"):
        _m.FROZEN_CONFIG = P.FROZEN_CONFIG
