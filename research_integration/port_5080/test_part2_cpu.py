"""CPU tests for the part-2 port (no GPU, no writes outside a temp dir). Run on the 3060 laptop or the 5080:
  VRDD_DATA_ROOT=<root with ImageNet-LAION-5K, *-L-6k> python -B -m research_integration.port_5080.test_part2_cpu
T1 build_p1_laion: LAION patch active in the archived runtime; every list hashes to the 3060 sample_id_sha256; batch layout.
T2 path mapping: E:\DOCO sample IDs map into VRDD_DATA_ROOT (first+last sample of every domain exists).
T3 run_sm_laion_linux import: sm_patch active (G.DOMAINS = 6 LAION corruptions, severity 3), Linux install hooks present.
T4 3060 provenance: exported lists equal the 3060 LAION samples.npz (sha256 in laion_ref/SOURCE_SHA256.json), when present.
"""
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

tmp = Path(tempfile.mkdtemp())
os.environ.setdefault("VRDD_5080_ROOT", str(tmp))
os.environ["VRDD_P1_ROOT"] = str(tmp / "LAION_P1" / "P1"); os.environ["VRDD_WORK_ROOT"] = str(tmp / "work_laion")
os.environ.setdefault("VRDD_LAION_P1_ROOT", os.environ["VRDD_P1_ROOT"]); os.environ.setdefault("VRDD_LAION_WORK_ROOT", os.environ["VRDD_WORK_ROOT"])
from research_integration.port_5080 import build_p1_laion as BL  # noqa: E402
from research_integration.port_5080 import laion_linux as LL  # noqa: E402
from research_integration.port_5080 import linux_paths as LP  # noqa: E402

ok = True
for st in LL.ST:
    lists = BL.load_lists(st)
    for c, v in lists.items():
        ref = json.loads((BL.B.REF / st / "domains" / v["key"] / "metrics.json").read_text(encoding="utf-8"))
        good = BL.B.rt.paths_hash(v["paths"]) == ref["sample_id_sha256"] and len(v["paths"]) == 9984 and \
            np.array_equal(v["batch_idx"], np.repeat(np.arange(156), 64))
        f0, f1 = LP.to_linux(v["paths"][0]), LP.to_linux(v["paths"][-1])
        if not (good and f0.is_file() and f1.is_file()):
            ok = False; print("FAIL", st, v["key"], good, f0, f1.is_file())
print("T1+T2 lists/hash/mapping:", "PASS" if ok else "FAIL", "| prefix", LP.CANONICAL_PREFIX, "| corruptions", BL.B.rt.CORRUPTIONS)
import subprocess  # noqa: E402  (T3 in its own process: the harness and the P1 builder never share one)
code = ("from research_integration.port_5080 import run_sm_laion_linux as RL, laion_linux as LL;"
        "import sys; t=tuple(RL.L.S.G.DOMAINS)==tuple(LL.CORR) and RL.L.S.rt.SEVERITY==3 and "
        "RL.L.S.rt.PROTOCOL_VERSION=='doco-table1-laion-p1-v1' and RL.L.S.STREAM=='places365';"
        "print(RL.L.S.G.DOMAINS, RL.L.LP.CANONICAL_PREFIX); sys.exit(0 if t else 1)")
r = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True)
t3 = r.returncode == 0
print("T3 harness patch:", "PASS" if t3 else "FAIL", r.stdout.strip()[-200:], "" if t3 else r.stderr[-800:])
src = LL.HERE / "laion_ref" / "SOURCE_SHA256.json"
srcroot = Path("E:/DOCO_PREPROCESSING/LAION_P1/P1")
if srcroot.is_dir():
    prov = json.loads(src.read_text())
    bad = [k for k, h in prov.items() if not k.startswith("dino/") and hashlib.sha256((srcroot / k.replace("/", "/domains/", 1)).read_bytes()).hexdigest() != h]
    print("T4 provenance:", "PASS" if not bad else f"FAIL {bad[:3]}")
sys.exit(0 if ok and t3 else 1)
